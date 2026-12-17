"""Optional CUDA kernels. No CUDA imports are needed for CPU operation."""
import os
import threading
import warnings
from pathlib import Path

import cv2 as cv
import numpy as np

_backend = None
_lock = threading.Lock()
_reason = 'cpu requested'


def configure(mode):
    global _backend, _reason
    _backend = None
    _reason = 'cpu requested'
    if mode == 'cpu':
        return
    try:
        _backend = Cuda()
        _reason = None
        print('CUDA enabled for SIFT matching and inverse projection', flush=True)
    except Exception as exc:
        _reason = type(exc).__name__
        print(f'Using CPU ({_reason}: {str(exc)[:160]})', flush=True)


def dispatch(operation, *args):
    global _backend, _reason
    backend = _backend
    if backend is None:
        return None
    try:
        return getattr(backend, operation)(*args)
    except Exception as exc:
        # Results are local to each call. Retry this operation on CPU before
        # any graph constraints or output pixels are committed.
        with _lock:
            if _backend is backend:
                _backend = None
                _reason = type(exc).__name__
                print(f'CUDA {operation} failed ({_reason}), continuing on CPU', flush=True)
        return None


def status():
    return dict(active='cuda' if _backend is not None else 'cpu', fallback=_reason)


class Cuda:
    def __init__(self):
        self.libraries = []
        if os.name == 'nt':
            import ctypes
            from importlib.metadata import distribution, PackageNotFoundError
            for name in ('cuda_runtime', 'cuda_nvrtc'):
                try:
                    dist = distribution('nvidia-' + name.replace('_', '-') + '-cu12')
                except PackageNotFoundError:
                    continue
                folder = Path(dist.locate_file('nvidia')) / name / 'bin'
                if folder.is_dir():
                    self.libraries.append(os.add_dll_directory(str(folder)))
                    for dll in folder.glob('nvrtc-builtins*.dll'):
                        self.libraries.append(ctypes.WinDLL(str(dll)))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='CUDA path could not be detected.*')
            import cupy as cp
        self.cp = cp
        self.device = cp.cuda.Device()
        if int(self.device.compute_capability) < 61 or self.device.mem_info[0] < 512 << 20:
            raise RuntimeError('insufficient device capability or free memory')
        # Use a private, bounded pool: long batches vary in raster size and
        # must not retain every previous stream's allocations indefinitely.
        self.pool = cp.cuda.MemoryPool()
        self.pool.set_limit(size=min(768 << 20, self.device.mem_info[0] // 2))
        self.module = cp.RawModule(code=KERNELS, options=('--fmad=false',))
        self.knn = self.module.get_function('nearest')
        self.warp = self.module.get_function('inverse_map')
        self.blur_x = self.module.get_function('blur_x')
        self.blur_y = self.module.get_function('blur_y')
        self.vote = self.module.get_function('vote')
        self.local = threading.local()

    def stream(self):
        if not hasattr(self.local, 'stream'):
            self.local.stream = self.cp.cuda.Stream(non_blocking=True)
        return self.local.stream

    def match(self, a, b):
        # OpenCV SIFT descriptors are 128 integral bins, stored as floats.
        if len(b) < 2 or len(a)*len(b) < 40000 or a.shape[1:] != (128,) or b.shape[1:] != (128,):
            return None
        packed = []
        for points in (a, b):
            bins = np.ascontiguousarray(points, dtype=np.uint8)
            if not np.array_equal(points, bins):
                return None
            packed.append(bins.view(np.uint32))
        cp = self.cp
        with cp.cuda.Device(self.device.id), self.stream(), cp.cuda.using_allocator(self.pool.malloc):
            x = cp.asarray(packed[0], blocking=True)
            y = cp.asarray(packed[1].T.copy(), blocking=True)
            out = cp.empty((len(a), 3), dtype=np.int32)
            self.knn((len(a),), (128,), (x, y, np.int32(len(b)), out))
            return out.get()

    def compare(self, current, warped, available, strict):
        cp = self.cp
        h, w = available.shape
        if (min(h, w) <= 28 or current.shape != (h, w) or warped.shape != (h, w)
                or current.dtype != np.float32 or warped.dtype != np.uint8 or available.dtype != bool
                or not all(a.flags.c_contiguous for a in (current, warped, available))):
            return None
        with cp.cuda.Device(self.device.id), self.stream(), cp.cuda.using_allocator(self.pool.malloc):
            block, grid = (256,), ((w*h+255)//256,)
            mask = cp.asarray(available, blocking=True)
            left = cp.asarray(current, blocking=True)
            right = cp.asarray(warped, blocking=True)
            tmp = cp.empty((h, w, 4), cp.float32)
            blurred = cp.empty((h, w, 2), cp.float32)
            flags = cp.empty((h, w), cp.uint8)
            args = (np.int32(w), np.int32(h))
            self.blur_x(grid, block, (*args, mask, left, right, tmp))
            self.blur_y(grid, block, (*args, mask, tmp, blurred))
            self.vote(grid, block, (*args, mask, blurred, np.int32(strict), flags))
            result = flags.get()
        # Small summation differences are possible across CPU SIMD builds.
        # Repeat the comparison on the CPU for decisions near either threshold.
        if result.max() == 3:
            return None
        return result != 0, result == 2

    def project(self, inv, size, scale):
        w, h = size
        if inv.dtype != np.float32 or inv.shape != (3, 3) or not inv.flags.c_contiguous or w*h >= 2**29:
            return None
        cp = self.cp
        with cp.cuda.Device(self.device.id), self.stream(), cp.cuda.using_allocator(self.pool.malloc):
            matrix = cp.asarray(inv, blocking=True)
            result = cp.empty((3, h, w), dtype=cp.float32)
            self.warp(((w*h+255)//256,), (256,),
                      (matrix, np.int32(w), np.int32(w*h), np.float32(scale), result))
            return result.get()


KERNELS = r"""
// A block evaluates every train descriptor for one query. Encode the
// train index in the low bits so equal distances have a stable order.
typedef unsigned long long Key;
__device__ void insert_key(Key k, Key& first, Key& second) {
    if (k < first) { second = first; first = k; }
    else if (k < second) second = k;
}
extern "C" __global__ void nearest(const unsigned *a, const unsigned *b, int n, int *out) {
    __shared__ Key best[128], next[128];
    int i = blockIdx.x, t = threadIdx.x;
    Key u = ~0ULL, v = ~0ULL;
    for (int j=t; j<n; j+=128) {
        unsigned d = 0;
        #pragma unroll
        for (int k=0; k<32; ++k) {
            unsigned x = a[i*32+k], y = b[k*n+j];
            d += __dp4a(x,x,0u) + __dp4a(y,y,0u) - 2*__dp4a(x,y,0u);
        }
        insert_key((Key(d)<<32)|j,u,v);
    }
    best[t]=u; next[t]=v;
    for (int k=64;k;k/=2) {
        __syncthreads();
        if (t<k) {
            insert_key(best[t+k],u,v);
            insert_key(next[t+k],u,v);
            best[t]=u; next[t]=v;
        }
    }
    if (!t) { out[3*i]=int(u); out[3*i+1]=int(u>>32); out[3*i+2]=int(v>>32); }
}

extern "C" __global__ void inverse_map(const float *m, int w, int n, float scale, float *out) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float x=i%w, y=i/w;
    float z=x*m[6]+y*m[7]+m[8];
    if (fabsf(z)<=1.e-9f) { out[i]=out[n+i]=-1; out[2*n+i]=0; return; }
    float u=(x*m[0]+y*m[1]+m[2])/z, v=(x*m[3]+y*m[4]+m[5])/z;
    float a=(m[0]-u*m[6])/z, b=(m[1]-u*m[7])/z;
    float c=(m[3]-v*m[6])/z, e=(m[4]-v*m[7])/z;
    float l=a*a+b*b+c*c+e*e, det=fabsf(a*e-b*c);
    float largest=sqrtf(.5f*(l+sqrtf(fmaxf(l*l-4*det*det,0.f))));
    out[i]=u; out[n+i]=v; out[2*n+i]=scale*det/fmaxf(largest,1.e-6f);
}

__constant__ float weights[29] = {WEIGHTS};
__device__ int mirror(int x,int n) {
    return x<0 ? -x : x>=n ? 2*n-2-x : x;
}
// Match OpenCV's 5-tap smoothing and sigma=7 exposure estimate, normalized
// by the same valid overlap. Store sums and counts in adjacent channels.
__device__ float small(int i) {
    return (i==0 ? 6.f : abs(i)==1 ? 4.f : 1.f)/16.f;
}
extern "C" __global__ void blur_x(int w,int h,const unsigned char *mask,
                                  const float *a,const unsigned char *b,float4 *tmp) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h) return;
    int x=i%w;
    float4 t=make_float4(0,0,0,0);
    for(int k=-28;k<=28;k++){
        int j=i-x+mirror(x+k,w);
        float m=mask[j], d=(a[j]-b[j])*m, v=weights[abs(k)];
        t.x+=m*v; t.y+=d*v;
        if(abs(k)<=2) {t.z+=m*small(k); t.w+=d*small(k);}
    }
    tmp[i]=t;
}
extern "C" __global__ void blur_y(int w,int h,const unsigned char *mask,
                                  const float4 *tmp,float2 *blurred) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h) return;
    if(!mask[i]) {blurred[i]=make_float2(0,0); return;}
    int y=i/w;
    float4 t=make_float4(0,0,0,0);
    for(int k=-28;k<=28;k++){
        float4 p=tmp[i+(mirror(y+k,h)-y)*w];
        float v=weights[abs(k)];
        t.x+=p.x*v; t.y+=p.y*v;
        if(abs(k)<=2) {t.z+=p.z*small(k); t.w+=p.w*small(k);}
    }
    float exposure=t.y/fmaxf(t.x,.01f);
    blurred[i]=make_float2(fabsf(t.w/fmaxf(t.z,.01f)-exposure),fabsf(exposure));
}
extern "C" __global__ void vote(int w,int h,const unsigned char *mask,
                                const float2 *blurred,int strict,unsigned char *flags) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h) return;
    flags[i]=0;
    if(!mask[i]) return;
    int x=i%w,y=i/w,count=0;
    float sum=0;
    for(int dy=-5;dy<=5;dy++)
        for(int dx=-5;dx<=5;dx++){
            int j=mirror(y+dy,h)*w+mirror(x+dx,w);
            sum+=blurred[j].x; count+=mask[j];
        }
    if(count<43) return;
    float err=sum/count-(strict?6.5f:9.5f), light=blurred[i].y-(strict?27.f:45.f);
    flags[i]=(err<0 && light<0) ? 2 : 1;
    if(fabsf(fmaxf(err,light))<.0002f) flags[i]=3;
}
""".replace('WEIGHTS', ','.join(f'{v:.10e}f' for v in cv.getGaussianKernel(57, 7)[28:, 0]))
