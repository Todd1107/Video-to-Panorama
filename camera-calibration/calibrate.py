"""Calibrate a MarsLogger checkerboard in the original encoded image coordinates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np


DEFAULT_PATTERN = (6, 9)  # columns and rows of interior corners
DEFAULT_SQUARE_SIZE_MM = 22.5
CRITERIA = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 20, 0.015)


class Checkerboard:
    def __init__(self, cols, rows, square_size_mm):
        self.pattern = (cols, rows)
        self.square_size_mm = square_size_mm
        self.square_size_m = square_size_mm / 1000
        self.grid = np.mgrid[:cols, :rows].T.reshape(-1, 2).astype(np.float32)
        self.centers = np.mgrid[:cols+1, :rows+1].T.reshape(-1, 1, 2).astype(np.float32) - 0.5
        self.parity = (np.indices((rows+1, cols+1)).sum(axis=0) % 2).astype(bool)
        self.object_points = np.column_stack((self.grid * self.square_size_m,
                                              np.zeros(len(self.grid), np.float32)))


def check_board(gray, corners, board, reference=None):
    """Check perimeter squares and choose a consistent orientation among equivalent grids."""
    cols, rows = board.pattern
    H, _ = cv.findHomography(board.grid, corners)
    if H is None:
        return None
    xy = cv.perspectiveTransform(board.centers, H).reshape(-1, 2)
    if not np.isfinite(xy).all():
        return None
    u, v = np.rint(xy).astype(int).T
    if min(u) < 0 or max(u) >= gray.shape[1] or min(v) < 0 or max(v) >= gray.shape[0]:
        return None
    levels = gray[v, u].reshape(rows+1, cols+1)
    a, b = np.median(levels[~board.parity]), np.median(levels[board.parity])
    if abs(a - b) < 24:
        return None
    # Rows/columns displaced onto the dark frame can otherwise appear to be a full board.
    expected = board.parity if b > a else ~board.parity
    consistent = (levels > (a + b) / 2) == expected
    if consistent.mean() < .95 or min(consistent.mean(0)) < .75 or min(consistent.mean(1)) < .7:
        return None
    ordered = corners.reshape(rows, cols, 2)
    dx = ordered[0, -1] - ordered[0, 0]
    dy = ordered[-1, 0] - ordered[0, 0]
    if dx[0] * dy[1] - dx[1] * dy[0] < 0:
        ordered = ordered[:, ::-1]
        expected = expected[:, ::-1]
    rotations = (0, 1, 2, 3) if cols == rows else (0, 2)
    # Prefer a light origin if the board permits it. Some layouts retain the
    # same colors after a half or quarter turn, so use the tracked ordering.
    preferred = [turn for turn in rotations if np.rot90(expected, turn)[0, 0]]
    candidates = [np.rot90(ordered, turn).reshape(-1, 1, 2) for turn in preferred or rotations]
    if reference is not None and len(candidates) > 1:
        ordered = min(candidates, key=lambda candidate: np.mean((candidate-reference)**2))
    else:
        ordered = candidates[0]
    return np.ascontiguousarray(ordered, dtype=np.float32)


def detect(gray, half, last_gray, last_corners, board, reference):
    corners = None
    if last_corners is not None:
        flow, st, _ = cv.calcOpticalFlowPyrLK(last_gray, half, last_corners, None)
        if st.all():
            back, st2, _ = cv.calcOpticalFlowPyrLK(half, last_gray, flow, None)
            if st2.all() and np.max(np.linalg.norm(back - last_corners, axis=2)) < 1.5:
                corners = check_board(half, flow, board, reference=flow)
    if corners is None:
        found, sb = cv.findChessboardCornersSB(half, board.pattern)
        if found:
            corners = check_board(half, sb, board, reference=reference)
    if corners is None:
        return None
    # OpenCV resize maps pixel centers via (x + 0.5) / scale - 0.5.
    full = (corners + .5) * 2 - .5
    refined = cv.cornerSubPix(gray, full, (5, 5), (-1, -1), CRITERIA)
    return check_board(gray, refined, board, reference=full)


def collect(session, out, board):
    ts = np.loadtxt(session / 'frame_timestamps.txt', dtype=np.int64, skiprows=1)
    if len(ts) < 2 or np.any(np.diff(ts) <= 0):
        raise ValueError('Non-monotonic camera timestamps')
    cap = cv.VideoCapture(str(session / 'movie.mp4'))
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    if not cap.isOpened():
        raise OSError(session / 'movie.mp4')
    size = tuple(int(cap.get(k)) for k in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT))
    if size[0] % 2 or size[1] % 2:
        raise ValueError('Expected even encoded dimensions')
    frames, observations, pts = [], [], []
    last_gray, last_half = None, None
    last_reference = None
    best_preview = -1.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index = len(pts)
        pts.append(cap.get(cv.CAP_PROP_POS_MSEC))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        half = cv.resize(gray, (size[0] // 2, size[1] // 2), interpolation=cv.INTER_AREA)
        reference = last_reference if frames and index < len(ts) and ts[index]-ts[frames[-1]] <= 500_000_000 else None
        corners = detect(gray, half, last_gray, last_half, board, reference)
        last_gray, last_half = half, None
        if corners is None:
            continue
        last_half = (corners + .5) * .5 - .5
        last_reference = last_half
        frames.append(index)
        observations.append(corners)
        extent = np.ptp(corners[:, 0, 0]) * np.ptp(corners[:, 0, 1])
        if best_preview < 0 or (index < 500 and extent > best_preview * 1.2):
            best_preview = extent
            cv.drawChessboardCorners(frame, board.pattern, corners, True)
            preview = cv.resize(frame, (size[0] // 2, size[1] // 2))
            cv.imencode('.jpg', preview)[1].tofile(out / 'board_preview.jpg')
        if index % 300 == 0:
            print(f'frame {index}, complete boards {len(frames)}', flush=True)
    rotation = cap.get(cv.CAP_PROP_ORIENTATION_META)
    cap.release()
    if len(pts) != len(ts):
        raise ValueError(f'{len(pts)} decoded frames versus {len(ts)} timestamps')
    timing_error = np.array(pts) - pts[0] - (ts - ts[0]) * 1e-6
    if np.max(np.abs(timing_error)) > np.median(np.diff(ts)) * 0.5e-6:
        raise ValueError('Encoder presentation times disagree with logger times by over half a frame')
    if not observations:
        raise ValueError(f'No complete checkerboard found with {board.pattern[0]} columns and '
                         f'{board.pattern[1]} rows of inner corners')
    return dict(indices=np.array(frames), points=np.array(observations), timestamps=ts,
                size=np.array(size), rotation=np.array(rotation), pts_diff_ms=np.abs(timing_error).max())


def fit(points, size, train, flags, object_points):
    views = [points[i] for i in train]
    err, K, dist, _, _ = cv.calibrateCamera([object_points] * len(views), views, size, None, None,
                                            flags=flags | cv.CALIB_USE_LU)
    return float(err), K, dist.ravel()


def pose(corners, K, dist, object_points):
    ok, rv, tv = cv.solvePnP(object_points, corners, K, dist)
    if not ok or tv[2, 0] <= 0:
        raise ValueError('Invalid checkerboard pose')
    predicted, _ = cv.projectPoints(object_points, rv, tv, K, dist)
    rms = np.sqrt(np.mean(np.sum((predicted - corners) ** 2, axis=2)))
    return float(rms), rv.ravel(), tv.ravel()


def rms_pose(ids, pts, K, dist, object_points):
    return np.array([pose(pts[i], K, dist, object_points)[0] for i in ids])


def full_raster_checks(size, K, dist):
    """Test radial monotonicity and numerical inversion over the encoded field."""
    w, h = size
    x, y = np.meshgrid(np.linspace(0, w - 1, 33), np.linspace(0, h - 1, 45))
    pixels = np.stack((x, y), axis=-1).reshape(-1, 1, 2)
    normalized = cv.undistortPoints(pixels, K, dist).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(normalized))))
    projected, _ = cv.projectPoints(rays, np.zeros(3), np.zeros(3), K, dist)
    error = float(np.linalg.norm(projected - pixels, axis=2).max())
    plain = (pixels.reshape(-1, 2) - K[:2, 2]) / K.diagonal()[:2]
    r2 = np.linspace(0, max((plain ** 2).sum(1).max(), (normalized ** 2).sum(1).max()), 512)
    k1, k2, p1, p2, k3 = dist
    slope = float((1 + 3*k1*r2 + 5*k2*r2**2 + 7*k3*r2**3).min())
    # Tangential terms may introduce a local fold even with a monotonic radial component.
    nxy = normalized.reshape(y.shape + (2,))
    ex, ey = np.gradient(nxy, axis=1), np.gradient(nxy, axis=0)
    jac = ex[..., 0]*ey[..., 1] - ex[..., 1]*ey[..., 0]
    return dict(radial_min_slope=slope, max_roundtrip_px=error,
                full_raster_valid=bool(slope > 0 and error < .25 and np.all(jac > 0)))


def run(data, out, fingerprint, board):
    ids, pts, ts = data['indices'], data['points'], data['timestamps']
    size = tuple(int(n) for n in data['size'])
    object_points = board.object_points
    # Alternating contiguous two-second blocks. One set selects the distortion model,
    # another tests the locked solution, and the remainder fits it.
    blocks = (ts[ids] - ts[0]) // 2_000_000_000 % 6
    candidates = np.flatnonzero(blocks < 4)
    samples = candidates[np.unique(ids[candidates] // 8, return_index=True)[1]]
    validation = np.flatnonzero(blocks == 4)[::4]
    test = np.flatnonzero(blocks == 5)[::4]
    if min(len(samples), len(validation), len(test)) < 10:
        raise RuntimeError('Insufficient board detections for separate train/selection/test')
    _, K0, d0 = fit(pts, size, samples, cv.CALIB_FIX_K3, object_points)
    initial = rms_pose(samples, pts, K0, d0, object_points)
    med = np.median(initial)
    cut = max(1.0, med + 4 * 1.4826 * np.median(abs(initial - med)))
    train = samples[initial <= cut]
    # Prefer the simpler lens model when validation accuracy differs by <= 0.02 px.
    models = [('radial-k1', cv.CALIB_FIX_K2 | cv.CALIB_FIX_K3 | cv.CALIB_ZERO_TANGENT_DIST),
              ('radial-k1-k2', cv.CALIB_FIX_K3 | cv.CALIB_ZERO_TANGENT_DIST),
              ('radial-k1-tangential', cv.CALIB_FIX_K2 | cv.CALIB_FIX_K3),
              ('radial-tangential', cv.CALIB_FIX_K3)]
    fits = []
    raster_checks = {}
    for name, flags in models:
        err, K, dist = fit(pts, size, train, flags, object_points)
        selection_errors = rms_pose(validation, pts, K, dist, object_points)
        raster_checks[name] = full_raster_checks(size, K, dist)
        if raster_checks[name]['full_raster_valid']:
            fits.append((float(np.median(selection_errors)), name, err, K, dist))
    if not fits:
        raise RuntimeError('No lens model is invertible across the encoded image')
    best = min(f[0] for f in fits)
    _, name, err, K, dist = next(f for f in fits if f[0] <= best + .02)
    observed = rms_pose(test, pts, K, dist, object_points)
    test_rms = float(np.sqrt(np.mean(observed ** 2)))
    p95 = float(np.percentile(observed, 95))
    validated = bool(err < 1.5 and p95 < 2.5 and test_rms < 1.5)
    all_poses = [(int(i), *pose(p, K, dist, object_points)) for i, p in zip(ids, pts)]
    with (out/'board_poses.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow('frame_index,timestamp_ns,rx,ry,rz,tx,ty,tz,rms_px'.split(','))
        for idx, pe, rv, tv in all_poses:
            if pe < 2.5:
                writer.writerow([idx, int(ts[idx]), *rv, *tv, pe])
    used_pts = pts[train].reshape(-1, 2)
    coverage = cv.contourArea(cv.convexHull(used_pts)) / np.prod(size)
    result = dict(validated=validated, K=K.tolist(), dist=dist.tolist(), image_size=size,
                  pixel_coordinates='encoded raster, orientation auto disabled, x right, y down',
                  opencv_version=cv.__version__, source_sha256=fingerprint, distortion_model=name,
                  checkerboard_inner_corners=board.pattern, square_size_m=board.square_size_m, decoded_frames=len(ts),
                  board_detections=len(ids), board_poses=sum(p[1]<2.5 for p in all_poses),
                  max_pts_difference_ms=float(data['pts_diff_ms']), rotation_metadata_deg=float(data['rotation']),
                  train_frames=ids[train].tolist(), selection_frames=ids[validation].tolist(),
                  test_frames=ids[test].tolist(), train_outlier_cutoff_px=cut,
                  selection_median_per_view_rms_px={f[1]:f[0] for f in fits},
                  full_raster_checks=raster_checks,
                  train_rms_px=err, test_rms_px=test_rms, test_median_px=float(np.median(observed)),
                  test_p95_per_view_rms_px=p95, training_corner_convex_hull_image_fraction=float(coverage),
                  training_corner_bbox_px=[used_pts.min(0).tolist(), used_pts.max(0).tolist()],
                  training_corner_hull_px=cv.convexHull(used_pts).reshape(-1, 2).tolist())
    (out/'intrinsics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    cols, rows = board.pattern
    report = f"""# 棋盘格内参标定

从 {len(ts)} 帧原始编码图像（{size[0]} × {size[1]}）中验证了 {len(ids)} 帧完整棋盘。实拍棋盘为 {cols+1} × {rows+1} 个方格，对应 {cols} × {rows} 个内角点，共 {cols*rows} 点，格边长 {board.square_size_mm:g} mm。角点检测后检查全部 {(cols+1)*(rows+1)} 个方格中心的交替亮度以剔除黑色外框误检。示意图见 board_preview.jpg。

按连续两秒区段划分用途。{len(train)} 个训练视图拟合内参，{len(validation)} 个独立视图选择畸变模型，锁定后在另 {len(test)} 个视图上只估计棋盘姿态并计算误差。训练角点的凸包覆盖 {coverage:.1%} 的画面，凸包外的镜头畸变由模型外推。

- OpenCV {cv.__version__}，模型 {name}
- 候选畸变模型须通过全画幅径向单调性、采样网格局部方向和像素往返误差检查；选定模型全幅采样最大往返误差 {raster_checks[name]['max_roundtrip_px']:.4f} px。这只验证几何可逆性，凸包之外没有棋盘精度验证。
- 训练重投影 RMS 为 {err:.3f} px
- 留出测试角点重投影 RMS 为 {test_rms:.3f} px，按帧 RMS 的第 95 百分位为 {p95:.3f} px
- 验证标准为训练及测试 RMS 均 < 1.5 px、留出按帧 RMS 第 95 百分位 < 2.5 px，结果为 {'通过' if validated else '未通过'}
- 焦距 fx、fy 为 {K[0,0]:.3f}、{K[1,1]:.3f} px，主点 cx、cy 为 {K[0,2]:.3f}、{K[1,2]:.3f} px
- OpenCV 畸变系数 k1、k2、p1、p2、k3 为 {dist.tolist()}

board_poses.csv 包含 {result['board_poses']} 个有效姿态，使用 Rodrigues 向量由棋盘坐标变换到相机坐标，平移为米。以逐帧原始时间戳配对，视频相对呈现时间和日志相对帧时间的最大差为 {result['max_pts_difference_ms']:.3f} ms。重投影 RMS 超过或等于 2.5 px 的姿态已剔除。intrinsics.json 给出完整参数及各集合的帧号。
"""
    (out/'report.md').write_text(report, encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['validated','K','dist','train_rms_px','test_rms_px','test_p95_per_view_rms_px','board_poses']}))
    if not validated:
        raise RuntimeError('Held-out intrinsics validation failed')


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, default=root.parent/'toBeConverted'/'checkerboard')
    ap.add_argument('--out', type=Path, default=root)
    ap.add_argument('--reuse-observations', action='store_true')
    ap.add_argument('--cols', type=int, default=DEFAULT_PATTERN[0],
                    help='Checkerboard inner corner columns (default: %(default)s).')
    ap.add_argument('--rows', type=int, default=DEFAULT_PATTERN[1],
                    help='Checkerboard inner corner rows (default: %(default)s).')
    ap.add_argument('--square-size-mm', type=float, default=DEFAULT_SQUARE_SIZE_MM,
                    help='Physical edge length of one square in mm (default: %(default)s).')
    args = ap.parse_args()
    if min(args.cols, args.rows) < 3:
        ap.error('--cols and --rows must each be at least 3 inner corners')
    if not np.isfinite(args.square_size_mm) or args.square_size_mm <= 0:
        ap.error('--square-size-mm must be a finite positive number')
    board = Checkerboard(args.cols, args.rows, args.square_size_mm)
    args.out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(2)
    h = hashlib.sha256()
    for file in ['movie.mp4', 'frame_timestamps.txt']:
        with (args.session/file).open('rb') as stream:
            for block in iter(lambda: stream.read(2**20), b''):
                h.update(block)
    fingerprint = h.hexdigest()
    cache = args.out/'checkerboard_observations.npz'
    if args.reuse_observations:
        with np.load(cache) as f:
            if str(f['source_sha256']) != fingerprint:
                raise ValueError('Observation input fingerprint mismatch')
            # Older caches were collected exclusively with the original 6 × 9 board.
            cached_pattern = tuple(f['checkerboard_inner_corners']) if 'checkerboard_inner_corners' in f else DEFAULT_PATTERN
            if cached_pattern != board.pattern:
                raise ValueError(f'Observation cache contains {cached_pattern} inner corners, requested {board.pattern}. '
                                 'Run again without --reuse-observations.')
            data = dict(f)
    else:
        data = collect(args.session, args.out, board)
        np.savez_compressed(cache, **data, source_sha256=fingerprint, checkerboard_inner_corners=board.pattern)
    run(data, args.out, fingerprint, board)


if __name__ == '__main__':
    main()
