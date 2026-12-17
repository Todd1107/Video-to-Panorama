"""Render verified ground directly from the recorded image and store large atlases sparsely."""

import hashlib
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import cv2 as cv
import numpy as np

from .. import accelerator


def image_pyramid(image):
    """Area-filtered source rasters for pixels whose ground footprint spans several samples."""
    h, w = image.shape[:2]
    return [image, *(cv.resize(image, (w//step, h//step), interpolation=cv.INTER_AREA)
                     for step in (2, 4, 8))]


def native_focus_weight(image, raw_map, allowed):
    """Estimate local detail relative to coarser contrast, only for source selection."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    fine = cv.GaussianBlur(gray, (0, 0), .65)
    medium = cv.GaussianBlur(gray, (0, 0), 1.25)
    coarse = cv.GaussianBlur(gray, (0, 0), 2.4)
    bands = []
    for a, b in ((fine, medium), (medium, coarse)):
        local = cv.boxFilter(cv.absdiff(a, b), cv.CV_32F, (55, 55))
        bands.append(cv.remap(local, *raw_map, cv.INTER_LINEAR))
    fine, coarse = bands
    weight = np.ones(allowed.shape, np.float32)
    textured = (allowed != 0) & (fine+coarse >= 3.)
    if np.count_nonzero(textured) < 100:
        return weight
    share = fine/(fine+coarse+1.)
    centre = np.median(share[textured])
    reliability = np.clip((fine+coarse-3.)/5., 0., 1.)
    weight[textured] += .15*reliability[textured]*np.clip((share[textured]-centre)/.16, -1., 1.)
    # Vary preference gradually so individual high-contrast marks do not split the seam.
    return cv.GaussianBlur(weight, (0, 0), 12.)


def bounded_cubic(source, u, v, usable, samples, supported=None):
    """Keep the cubic estimate within the four bracketing recorded samples."""
    mask = (usable if supported is None else supported).astype(np.uint8)
    x, y, w, h = cv.boundingRect(mask)
    if not w:
        return
    roi = np.s_[y:y+h, x:x+w]
    candidate = cv.remap(source, u[roi], v[roi], cv.INTER_CUBIC)
    # Keep the narrower bilinear footprint at coverage boundaries.
    cv.copyTo(samples[roi], (~usable[roi]).astype(np.uint8), candidate)
    # Restore a little edge contrast within one frame, before clamping to
    # recorded colours. Ignore weak variation and unsupported neighbours.
    gray = cv.cvtColor(candidate, cv.COLOR_BGR2GRAY)
    # Normalize the filter over witnessed samples only. Missing neighbours
    # must not become a dark halo or disable contrast along the whole edge.
    valid = mask[roi].astype(np.float32)
    mass = cv.GaussianBlur(valid, (3, 3), .85, borderType=cv.BORDER_CONSTANT)
    total = cv.GaussianBlur(gray*valid, (3, 3), .85, borderType=cv.BORDER_CONSTANT)
    smooth = np.rint(total/np.maximum(mass, .01)).astype(np.uint8)
    detail = cv.subtract(gray, smooth, dtype=cv.CV_16S)
    correction = np.clip(np.rint(detail.astype(np.float32)*np.float32(.16)), -4, 4).astype(np.int16)
    correction[mass < .70] = 0
    cv.add(candidate, cv.merge([correction]*3), dst=candidate, dtype=cv.CV_8U)
    ix, iy = np.floor(u[roi]+1/64), np.floor(v[roi]+1/64)
    # A top-left anchored 2 脳 2 filter gives the same four source samples
    # for every destination pixel without gathering each neighbour separately.
    kernel = np.ones((2, 2), np.uint8)
    lower = cv.erode(source, kernel, anchor=(0, 0))
    upper = cv.dilate(source, kernel, anchor=(0, 0))
    low = cv.remap(lower, ix, iy, cv.INTER_NEAREST)
    high = cv.remap(upper, ix, iy, cv.INTER_NEAREST)
    cv.max(candidate, low, candidate)
    cv.min(candidate, high, candidate)
    cv.copyTo(candidate, mask[roi], samples[roi])


def native_samples(pyramid, raw_map, support, transform, size):
    """Compose inverse ground projection and lens maps before sampling the original colours."""
    confirmed = cv.warpPerspective((support != 0).astype(np.float32), transform, size) >= 1.
    colour = np.zeros((*size[::-1], 3), np.uint8)
    quality = np.ones(size[::-1], np.float32)
    if not np.any(confirmed):
        return colour, confirmed, quality

    inv = np.linalg.inv(transform).astype(np.float32)
    raw_h, raw_w = pyramid[0].shape[:2]
    projection = accelerator.dispatch('project', inv, size, raw_w/support.shape[1])
    if projection is None:
        dy, dx = np.ogrid[:size[1], :size[0]]
        dx, dy = dx.astype(np.float32), dy.astype(np.float32)
        z = dx*inv[2, 0]+dy*inv[2, 1]+inv[2, 2]
        good = np.abs(z) > 1e-9
        wx = np.divide(dx*inv[0, 0]+dy*inv[0, 1]+inv[0, 2], z, where=good, out=np.full_like(z, -1))
        wy = np.divide(dx*inv[1, 0]+dy*inv[1, 1]+inv[1, 2], z, where=good, out=np.full_like(z, -1))
    else:
        wx, wy, density = projection
        good = wx != -1
    raw_x = cv.remap(raw_map[0], wx, wy, cv.INTER_LINEAR, borderValue=-1)
    raw_y = cv.remap(raw_map[1], wx, wy, cv.INTER_LINEAR, borderValue=-1)
    confirmed &= good & (raw_x >= 0) & (raw_x < raw_w-1) & (raw_y >= 0) & (raw_y < raw_h-1)

    if projection is None:
        # Estimate the least densely sampled ground direction. Work pixels are still used for
        # registration. This derivative describes only how the source will be sampled.
        z = np.where(confirmed, z, 1.)
        a = (inv[0, 0]-wx*inv[2, 0])/z
        b = (inv[0, 1]-wx*inv[2, 1])/z
        c = (inv[1, 0]-wy*inv[2, 0])/z
        e = (inv[1, 1]-wy*inv[2, 1])/z
        length = a*a+b*b+c*c+e*e
        det = np.abs(a*e-b*c)
        largest = np.sqrt(.5*(length+np.sqrt(np.maximum(length*length-4*det*det, 0.))))
        density = raw_w/support.shape[1] * det/np.maximum(largest, 1e-6)
    else:
        density[~confirmed] = 0
    quality = np.clip(density, .45, 2.2)**.32

    # Apply an area prefilter only when both axes minify. If the filter could span
    # an unverified edge, use the direct native sample there.
    pending = confirmed.copy()
    for level in range(len(pyramid)-1, -1, -1):
        source = pyramid[level]
        if level:
            take = pending & (density >= (1 << level))
            if not np.any(take):
                continue
            radius = int(np.ceil((1 << level)*support.shape[1]/raw_w))
            safe = cv.erode(support, np.ones((2*radius+1, 2*radius+1), np.uint8),
                            borderType=cv.BORDER_CONSTANT, borderValue=0)
            take &= cv.remap((safe != 0).astype(np.float32), wx, wy, cv.INTER_LINEAR) >= 1.
        else:
            take = pending
        if not np.any(take):
            continue
        x, y, w, h = cv.boundingRect(take.astype(np.uint8))
        region = np.s_[y:y+h, x:x+w]
        u = (raw_x[region]+.5)*(source.shape[1]/raw_w)-.5
        v = (raw_y[region]+.5)*(source.shape[0]/raw_h)-.5
        samples = cv.remap(source, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        if level == 0:
            # Keep wider interpolation kernels away from the boundary of verified ground.
            radius = int(np.ceil(2*support.shape[1]/raw_w))+1
            safe = cv.erode(support, np.ones((2*radius+1, 2*radius+1), np.uint8),
                            borderType=cv.BORDER_CONSTANT, borderValue=0)
            interior = cv.remap((safe != 0).astype(np.float32), wx[region], wy[region], cv.INTER_LINEAR) >= 1.
            usable = take[region] & interior & (u >= 1.) & (u < raw_w-2.) & (v >= 1.) & (v < raw_h-2.)
            bounded_cubic(source, u, v, usable, samples, take[region])
        cv.copyTo(samples, take[region].astype(np.uint8), colour[region])
        pending &= ~take
    return colour, confirmed, quality


def curb_preference(score, origin, ground_to_image, pose, lines):
    """Downweight grazing views near verified curb segments without changing support."""
    if not lines:
        return
    inv = np.linalg.inv(ground_to_image)
    left, top = origin
    y, x = np.ogrid[top:top+score.shape[0], left:left+score.shape[1]]
    x, y = x.astype(np.float32), y.astype(np.float32)
    for line in lines:
        normal = np.asarray(line['normal'])
        camera = normal @ pose[:2]
        radius = 1.35 * np.exp(pose[3])
        if abs(camera-line['offset']) + .45 <= radius:
            continue
        # For a raised object the apparent displacement across the curb
        # scales with camera-to-contact distance along the normal.
        a, b, c = (normal @ inv[:2]).astype(np.float32)
        across = a*x + b*y + c
        band = np.clip((.45 - abs(across - np.float32(line['offset']))) / .18, 0, 1)
        if not band.any():
            continue
        axis = np.array([-normal[1], normal[0]])
        a, b, c = (axis @ inv[:2]).astype(np.float32)
        along = a*x + b*y + c
        low, high = line['extent']
        band *= np.clip(1 + np.minimum(along-low, high-along)/.5, 0, 1)
        ratio = np.float32(radius) / np.maximum(abs(across-np.float32(camera)), np.float32(radius))
        score *= 1 - band*(1 - ratio*ratio)


def coherent_winners(scores, score, confirmed):
    """Resolve near ties by local agreement to avoid fragmented seams."""
    wins = confirmed & (score > scores)
    overlap = confirmed & (scores > 0)
    if not np.any(overlap):
        return wins
    # Neither a hole nor an uncovered part of the new view gets a vote.
    votes = (wins & overlap).astype(np.int16) * 2 - overlap
    margin = cv.boxFilter(votes, -1, (9, 9), normalize=False, borderType=cv.BORDER_CONSTANT)
    close = overlap & (np.minimum(score, scores) >= .85*np.maximum(score, scores))
    wins |= close & (margin >= 9)
    wins &= ~(close & (margin <= -9))
    return wins


def select_samples(canvas, scores, owners, colour, score, confirmed, frame_number):
    """Assign a pixel to one verified source frame, without blending across poses."""
    wins = coherent_winners(scores, score, confirmed)
    assign_samples(canvas, scores, owners, colour, score, wins, frame_number)


def assign_samples(canvas, scores, owners, colour, score, wins, frame_number):
    if canvas.strides[1] == 4 and scores.strides[1] == scores.itemsize:
        mask = wins.astype(np.uint8)
        # copyTo needs matching types to update the existing score buffer.
        cv.copyTo(score.astype(scores.dtype, copy=False), mask, scores)
        cv.copyTo(cv.cvtColor(colour, cv.COLOR_BGR2BGRA), mask, canvas)
    else:
        # The disk-backed detail tile stores fields interleaved, so its views
        # have a pixel stride that OpenCV cannot use as a destination.
        np.copyto(scores, score, where=wins)
        np.copyto(canvas[:, :, :3], colour, where=wins[:, :, None])
        canvas[:, :, 3][wins] = 255
    owners[wins] = frame_number+1


def encode_source(owners):
    if owners.dtype == np.uint16:
        return owners
    encoded = np.zeros((*owners.shape, 3), np.uint16)
    encoded[:, :, 0] = owners & 65535
    encoded[:, :, 1] = owners >> 16
    return encoded


class DetailTiles:
    """Disk-backed tiles sharing one global ground projection and source index."""

    tile_size = 1024

    def __init__(self, scratch, size, ground_to_pixels, owner_dtype):
        self.scratch = scratch
        self.width, self.height = map(int, size)
        self.transform = ground_to_pixels
        self.dtype = np.dtype([('pixels', 'u1', 4), ('score', '<f4'), ('source', owner_dtype)])
        self.positions = set()

    def tile(self, x, y, mode):
        path = self.scratch/f'{x}-{y}.bin'
        shape = (min(self.tile_size, self.height-y), min(self.tile_size, self.width-x))
        return np.memmap(path, dtype=self.dtype, mode=mode, shape=shape)

    def compose(self, left, top, colour, score, confirmed, frame_number):
        right, bottom = left+confirmed.shape[1], top+confirmed.shape[0]
        step = self.tile_size
        # Score the whole projected view before splitting it into tiles, so
        # pixels on opposite sides of a tile boundary vote together.
        previous = np.zeros_like(score)
        parts = []
        for y in range(top//step*step, bottom, step):
            sy, ey = max(y, top), min(y+step, bottom)
            for x in range(left//step*step, right, step):
                sx, ex = max(x, left), min(x+step, right)
                view = np.s_[sy-top:ey-top, sx-left:ex-left]
                if not np.any(confirmed[view]):
                    continue
                coord = (x, y)
                area = np.s_[sy-y:ey-y, sx-x:ex-x]
                if coord in self.positions:
                    previous[view] = self.tile(x, y, 'r')[area]['score']
                parts.append((coord, area, view))
        wins = coherent_winners(previous, score, confirmed)
        for coord, area, view in parts:
            if not np.any(wins[view]):
                continue
            tile = self.tile(*coord, 'r+' if coord in self.positions else 'w+')[area]
            assign_samples(tile['pixels'], tile['score'], tile['source'], colour[view], score[view],
                           wins[view], frame_number)
            self.positions.add(coord)

    def write(self, path, clip):
        manifest = []
        total = 0
        with ZipFile(path, 'w', compression=ZIP_STORED) as archive:
            for x, y in sorted(self.positions, key=lambda coord: coord[::-1]):
                tile = self.tile(x, y, 'r')
                pixels = np.array(tile['pixels'], copy=True, order='C')
                owners = np.array(tile['source'], copy=True, order='C')
                clip(pixels, owners, np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]])@self.transform)
                count = int(np.count_nonzero(owners))
                if not count:
                    continue
                paths = [f'panorama/{y}_{x}.png', f'source_frame/{y}_{x}.png']
                for name, image in zip(paths, (pixels, encode_source(owners))):
                    ok, contents = cv.imencode('.png', image, [cv.IMWRITE_PNG_COMPRESSION, 3])
                    if not ok:
                        raise OSError(f'Cannot encode {name}')
                    archive.writestr(ZipInfo(name), contents.tobytes())
                manifest.append(dict(origin_px=[x, y], image_size_px=list(owners.shape[::-1]),
                                     panorama=paths[0], source_frame=paths[1], covered_pixels=count))
                total += count
        if not total:
            raise ValueError('No validated ground-detail tiles.')
        return dict(archive=path.name, image_size_px=[self.width, self.height], tile_size_px=self.tile_size,
                    H_ground_units_to_px=self.transform.tolist(), covered_pixels=total, tiles=manifest)


def file_sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()
