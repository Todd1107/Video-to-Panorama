"""Convert MarsLogger road sessions to a locally planar orthophoto, in relative units."""
import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from . import accelerator
from .rendering.road_raster import curb_preference
from .registration.road_bundle import ground_to_ray
from .registration.road_geometry import mask_hull
from .registration.road_loops import find_revisits
from .registration.road_refine import refine_straight_sections
from .rendering.road_coverage import TURN_SUPPORT_CONFIDENCE, supported_ground
from .rendering.road_orientation import output_orientation
from .rendering.road_raster import (DetailTiles, encode_source, file_sha256, image_pyramid, native_focus_weight,
                                   native_samples, select_samples)


ROOT = Path(__file__).resolve().parents[1]
WORK_WIDTH = 720
PIXELS_PER_HEIGHT = 420.0
MAX_OVERVIEW_PIXELS = 64_000_000
MAX_OVERVIEW_SIDE = 28_000
# Raw encoded portrait coordinates for these sideways-held landscape recordings.
# The wide, near end is on the left of the stored frame.
ROI = np.array([[.012, .07], [.012, .93], [.54, .70], [.54, .30]])
FEATURE_ROI = np.array([[.006, .04], [.006, .96], [.70, .67], [.70, .33]])
CURB_ROI = np.array([[.003, .005], [.003, .995], [.68, .995], [.68, .005]])
# Approach left/right, departure left/right, then the approach's pavement joint.
ROAD_LINE_ANGLE_COLUMNS = [0, 0, 3, 3, 0]
ROAD_LINE_OFFSET_COLUMNS = [1, 2, 4, 5, 6]

FLOW_OPTIONS = dict(winSize=(25, 25), maxLevel=3,
                    criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 25, .02))


@dataclass
class Frame:
    number: int
    t: float
    gray: np.ndarray
    pixels: np.ndarray
    descriptors: np.ndarray
    prior: np.ndarray
    exposure_ms: float | None
    rotational_blur_px: float | None
    imu_heading: float | None = None


@dataclass
class Edge:
    i: int
    j: int
    left: np.ndarray
    right: np.ndarray
    held_left: np.ndarray
    held_right: np.ndarray
    inliers: int
    kind: str
    method: str


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def plane_basis(pitch, roll):
    c, s = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    up = np.stack([cp*c, cp*s, -sp], axis=-1)
    side = np.stack([-s, c, np.zeros_like(c)], axis=-1)
    forward = np.stack([sp*c, sp*s, cp], axis=-1)
    return np.stack([side, -forward, -up], axis=-2)


def plane_h(pose):
    x, y, yaw, logh, pitch, roll = pose
    c, s = np.cos(yaw)*np.exp(logh), np.sin(yaw)*np.exp(logh)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.]]) @ plane_basis(pitch, roll)


def points_h(H, points):
    homogeneous = np.c_[points, np.ones(len(points))] @ H.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def frame_logs(folder):
    times = np.loadtxt(folder/'frame_timestamps.txt', dtype=np.int64, skiprows=1, ndmin=1)
    imu = np.loadtxt(folder/'gyro_accel.csv', delimiter=',', skiprows=1, ndmin=2)
    if len(times) < 2 or len(imu) < 3 or np.any(np.diff(times)<=0) or np.any(np.diff(imu[:, 0])<=0):
        raise ValueError(f'Insufficient or non-monotone timestamps in {folder}')
    with (folder/'movie_metadata.csv').open(encoding='utf-8-sig', newline='') as f:
        meta = sorted(csv.DictReader(f), key=lambda row: int(row['Timestamp[nanosec]']))
    exposure_ns = np.full(len(times), np.nan)
    stats = dict(metadata_rows=len(meta), matched_frames=0,
                 matching='nearest clock timestamp within 0.45 median frame periods')
    if not meta:
        return times, imu, exposure_ns, stats
    meta_ts = np.array([int(row['Timestamp[nanosec]']) for row in meta], dtype=np.int64)
    # Metadata rows are optional. Resolve via nearest time, never by row index.
    nearest = np.searchsorted(meta_ts, times).clip(0,len(meta_ts)-1)
    prev = (nearest-1).clip(0)
    nearest = np.where(abs(meta_ts[prev]-times)<abs(meta_ts[nearest]-times),prev,nearest)
    matched = abs(meta_ts[nearest]-times) < np.median(np.diff(times))*.45
    exposure = np.array([float(row.get('Exposure time[nanosec]') or 'nan') for row in meta])
    exposure_ns[matched] = exposure[nearest[matched]]
    readout = np.array([float(row.get('Frame readout time[nanosec]') or 'nan') for row in meta])
    logged_readout = readout[nearest[matched]]
    logged_readout = logged_readout[np.isfinite(logged_readout) & (logged_readout > 0)]
    stats['matched_frames'] = int(matched.sum())
    stats['median_readout_ms'] = float(np.median(logged_readout)*1e-6) if logged_readout.size else None
    return times, imu, exposure_ns, stats


def feature_mask(shape, polygon):
    h, w = shape[:2]
    mask = np.zeros((h,w), np.uint8)
    cv.fillConvexPoly(mask, np.int32(np.round(polygon*[w-1,h-1])), 255)
    return mask


def ground_mask(valid, ray_grid, direction, min_depth):
    ray_x, ray_y = ray_grid
    depth = ray_x*direction[0] + ray_y*direction[1] + direction[2]
    return (depth >= min_depth).astype(np.uint8) * valid


def feature_seeds(gray, mask):
    # A local corner threshold keeps asphalt eligible beside high-contrast pavement markings.
    seeds = []
    for top in range(0, gray.shape[0], 120):
        for left in range(0, gray.shape[1], 120):
            tile = np.s_[top:top+120, left:left+120]
            corners = cv.goodFeaturesToTrack(gray[tile], 14, .025, 10, mask=mask[tile], blockSize=5)
            if corners is not None:
                seeds.append(corners.reshape(-1, 2) + np.float32([left, top]))
    return np.ascontiguousarray(np.concatenate(seeds)) if seeds else np.empty((0, 2), np.float32)


def step_tracks(previous, gray, tracks, valid):
    if not tracks:
        return []
    # OpenCV builds the same image pyramids for every call. Track all anchors
    # for this image pair together, then apply the minimum size per anchor.
    pixels = tracks[0][2] if len(tracks) == 1 else np.concatenate([points for _, _, points in tracks])
    target, ok, errors = cv.calcOpticalFlowPyrLK(previous, gray, pixels, None, **FLOW_OPTIONS)
    reverse, back, _ = cv.calcOpticalFlowPyrLK(gray, previous, target, None, **FLOW_OPTIONS)
    x, y = np.rint(target).astype(int).T
    h, w = valid.shape
    kept = (ok.ravel() != 0) & (back.ravel() != 0) & (errors.ravel() < 24)
    kept &= np.linalg.norm(reverse-pixels, axis=1) < .75
    kept &= (x >= 3) & (x < w-3) & (y >= 3) & (y < h-3)
    kept &= valid[y.clip(0, h-1), x.clip(0, w-1)] > 0
    updated = []
    offset = 0
    for anchor, origin, points in tracks:
        end = offset + len(points)
        keep = kept[offset:end]
        if keep.sum() >= 20:
            updated.append((anchor, origin[keep], target[offset:end][keep]))
        offset = end
    return updated


def worker_count():
    return max(1, min(5, (os.cpu_count() or 2)//3))


def describe(gray, region):
    sift = cv.SIFT_create(nfeatures=2400, contrastThreshold=.012, edgeThreshold=12)
    kp, des = sift.detectAndCompute(gray, region)
    return np.array([k.pt for k in kp], np.float32).reshape(-1, 2), des


def prepare(folder, calib, joint, review=None, maximum_spacing=7):
    times, imu, exposure_ns, metadata = frame_logs(folder)
    if not joint.get('rotation_validated') or not calib.get('validated'):
        raise ValueError('Validated camera intrinsics and camera/IMU rotation are required.')
    imu_t = (imu[:,0]-times[0])*1e-9
    if joint.get('time_offset_validated'):
        imu_t += joint['time_offset_camera_minus_imu_s']
    R = np.array(joint['rotation_imu_to_camera'],float)
    a_cam = imu[:,4:7] @ R.T
    t = (times-times[0])*1e-9
    gyro_cam = (imu[:, 1:4]-np.asarray(joint['gyro_bias_imu_rad_s'])) @ R.T
    up = a_cam/np.maximum(np.linalg.norm(a_cam, axis=1, keepdims=True), 1e-6)
    yaw_rate = -np.sum(gyro_cam*up, axis=1)
    heading = np.r_[0., np.cumsum(.5*(yaw_rate[1:]+yaw_rate[:-1])*np.diff(imu_t))]
    width, height = calib['image_size']
    wh = (WORK_WIDTH, int(round(height*WORK_WIDTH/width)))
    if abs(wh[1]/height-wh[0]/width)>1e-6:
        raise ValueError('Working raster must preserve aspect ratio.')
    scale = wh[0]/width
    # Exact OpenCV resize pixel-centre convention.
    resize = np.array([[scale,0,(scale-1)/2],[0,scale,(scale-1)/2],[0,0,1.]])
    K = resize @ np.array(calib['K'],float)
    D = np.array(calib['dist'],float)
    mx,my = cv.initUndistortRectifyMap(K,D,None,K,wh,cv.CV_32FC1)
    valid = ((mx>=1)&(mx<wh[0]-2)&(my>=1)&(my<wh[1]-2)).astype(np.uint8)*255
    feature_region = cv.bitwise_and(feature_mask(valid.shape,FEATURE_ROI),valid)
    automatic = review is None or review['first_timestamp_ns'] != int(times[0])
    ray_grid = ((np.arange(wh[0], dtype=np.float32)[None, :] - K[0, 2])/K[0, 0],
                (np.arange(wh[1], dtype=np.float32)[:, None] - K[1, 2])/K[1, 1])
    descriptions = deque()
    cap = cv.VideoCapture(str(folder/'movie.mp4'))
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    if [int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))] != [width,height]:
        raise ValueError('Video and calibration sizes differ.')
    frames=[]; next_number=0; gr=np.linalg.norm(imu[:,1:4],axis=1)
    temporal_tracks = {}
    active_tracks = []
    previous = None
    pts_origin_ms = None
    pts_error_ms = []
    def finish_descriptor(index):
        frames[index].pixels, frames[index].descriptors = descriptions.popleft().result()

    def decode(n):
        if not cap.grab():
            raise ValueError(f'Video ended before timestamp {n}')
        ok, bgr = cap.retrieve()
        if not ok:
            raise ValueError(f'Cannot decode frame {n}')
        g = cv.cvtColor(cv.resize(bgr, wh, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
        return cv.remap(g, mx, my, cv.INTER_LINEAR), cap.get(cv.CAP_PROP_POS_MSEC)

    # Only the single decoder touches the capture. Keep a bounded read-ahead
    # while the main thread runs sequential forward/backward flow.
    with ThreadPoolExecutor(max_workers=worker_count()) as pool, ThreadPoolExecutor(1) as decoder:
        queued = deque()
        for n, tn in enumerate(t):
            keyframe = n >= next_number or n == len(t)-1
            if automatic:
                while len(queued) < 3 and n+len(queued) < len(t):
                    queued.append(decoder.submit(decode, n+len(queued)))
                gray, pts_ms = queued.popleft().result()
            elif keyframe:
                gray, pts_ms = decode(n)
            else:
                if not cap.grab():
                    raise ValueError(f'Video ended before timestamp {n}')
                continue
            if automatic:
                active_tracks = step_tracks(previous, gray, active_tracks, valid)
                previous = gray
            if not keyframe:
                continue
            if pts_origin_ms is None:
                pts_origin_ms = pts_ms
            pts_error_ms.append(abs(pts_ms-pts_origin_ms-tn*1000))
            w = np.exp(-.5*((imu_t-tn)/.5)**2) / (1+((np.linalg.norm(a_cam,axis=1)-9.81)/1.5)**2)
            mean_up = np.average(a_cam,weights=w,axis=0)
            mean_up /= np.linalg.norm(mean_up)
            angles = np.array([np.arcsin(-mean_up[2]),np.arctan2(mean_up[1],mean_up[0])])
            region = ground_mask(valid, ray_grid, -mean_up, .32) if automatic else feature_region
            if len(descriptions) >= 2*worker_count():
                finish_descriptor(len(frames)-len(descriptions))
            descriptions.append(pool.submit(describe, gray, region))
            if automatic:
                for anchor, origin, pixels in active_tracks:
                    temporal_tracks[(anchor, len(frames))] = (origin, pixels)
                active_tracks = [track for track in active_tracks if track[0] == len(frames)-1]
                seeds = feature_seeds(gray, region)
                if len(seeds) >= 20:
                    active_tracks.append((len(frames), seeds, seeds))
            exposure_ms = float(exposure_ns[n]*1e-6) if exposure_ns[n] > 0 else None
            gyro_rate = float(np.interp(tn, imu_t, gr, left=np.nan, right=np.nan))
            blur_px = None
            if exposure_ms is not None and np.isfinite(gyro_rate):
                blur_px = float(exposure_ms*1e-3*gyro_rate*np.mean(np.diag(K)[:2]))
            imu_heading = float(np.interp(tn, imu_t, heading)) if imu_t[0] <= tn <= imu_t[-1] else None
            frames.append(Frame(n,float(tn),gray,None,None,angles,exposure_ms,blur_px,imu_heading))
            near = abs(imu_t-tn)<.5
            spin = max(gr[near]) if np.any(near) else 0
            next_number = n+min(maximum_spacing, 2 if spin>1.5 else 4 if spin>.65 else 7)
        while descriptions:
            finish_descriptor(len(frames)-len(descriptions))
    if cap.grab():
        raise ValueError('Video has more frames than timestamps.')
    cap.release()
    if len(frames)<2:
        raise ValueError('Too few usable frames.')
    metadata['max_keyframe_video_log_time_error_ms'] = float(max(pts_error_ms))
    if max(pts_error_ms) > .5*np.median(np.diff(t))*1000:
        raise ValueError('Video presentation times disagree with the frame timestamps.')
    if not automatic and np.max(np.abs(np.array([f.prior[1] for f in frames]))) > np.deg2rad(65):
        raise ValueError('Road mask is configured for near-ground on the left of the encoded image.')
    return frames,K,resize,(mx,my),valid,metadata,times,temporal_tracks if automatic else None


def match(a,b,strict):
    if a.descriptors is None or b.descriptors is None:
        return None
    distances = accelerator.dispatch('match', a.descriptors, b.descriptors)
    ratio = .74 if strict else .8
    if distances is None:
        pairs = cv.BFMatcher(cv.NORM_L2).knnMatch(a.descriptors, b.descriptors, k=2)
        raw = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < ratio*n.distance]
    else:
        first, second = np.sqrt(distances[:, 1:].astype(np.float32)).T
        passed = np.flatnonzero(first < ratio*second.astype(np.float64))
        raw = [cv.DMatch(int(i), int(distances[i, 0]), float(first[i])) for i in passed]
    raw.sort(key=lambda m: m.distance)
    keep=[]; used=set()
    for m in raw:
        if m.trainIdx not in used:
            used.add(m.trainIdx);keep.append(m)
    if len(keep)<20:
        return None
    p=np.array([a.pixels[m.queryIdx] for m in keep])
    q=np.array([b.pixels[m.trainIdx] for m in keep])
    return verify_matches(p, q, strict)


def verify_matches(p, q, strict):
    # Withhold BEFORE RANSAC; independent residuals include mismatched descriptors.
    hold = np.arange(len(p))%5==3
    if hold.sum()<4:
        return None
    H,good=cv.findHomography(p[~hold],q[~hold],cv.USAC_MAGSAC,2.2,maxIters=3000)
    if H is None:
        return None
    p0,q0=p[~hold][good.ravel()>0],q[~hold][good.ravel()>0]
    area=cv.contourArea(cv.convexHull(p0)) if len(p0)>3 else 0
    if len(p0)<(28 if strict else 15) or area<1800:
        return None
    hp,hq=p[hold],q[hold]
    # Score all held-out putative matches. Require an independent consensus.
    hold_err=np.linalg.norm(points_h(H,hp)-hq,axis=1)
    if np.count_nonzero(hold_err<3)<max(4,len(hp)*(.65 if strict else .45)):
        return None
    # Bound per-edge influence; retain most precise match in each spatial cell first.
    order=np.argsort(np.linalg.norm(points_h(H,p0)-q0,axis=1))
    cells={}
    for ix in order:
        cells.setdefault(tuple((p0[ix]/42).astype(int)),[]).append(ix)
    ranked=sorted([(rank,idx) for group in cells.values() for rank,idx in enumerate(group)])
    take=[idx for _,idx in ranked[:72]]
    return p0[take],q0[take],hp,hq,len(p0)


def curb_observations(frames, ids, K, review):
    """Load curb observations and the longitudinal pavement joint, when annotated."""
    if review is None or 'curb_observations' not in review:
        return None
    frame_index = {frames[i].number: j for j, i in enumerate(ids)}
    image_size = np.array(frames[0].gray.shape[::-1])
    records = [(frame_index[item['frame']], item['side'], item['points'], item['held_out'])
               for item in review['curb_observations'] if item['frame'] in frame_index]
    if not records:
        raise ValueError('No registered keyframes with curb observations.')
    frame_ids, sides, segments, holdout = zip(*records)
    pixels = np.asarray(segments) * (image_size - 1)
    rays = points_h(np.linalg.inv(K), pixels.reshape(-1, 2))
    repeats = pixels.shape[1]
    return (np.repeat(frame_ids, repeats), np.repeat(sides, repeats),
            np.c_[rays, np.ones(len(rays))], np.repeat(holdout, repeats))


def fit_curbs(ground, sides):
    """Fit a shared normal and separate offsets to the two curbs of each road."""
    groups = []
    for pair in (0, 2):
        left = ground[sides == pair]
        right = ground[sides == pair+1]
        if min(len(left), len(right)) < 4:
            raise ValueError('Both sides of each road need curb observations.')
        _, _, axes = np.linalg.svd(np.vstack((left-left.mean(axis=0), right-right.mean(axis=0))),
                                   full_matrices=False)
        normal = axes[-1]
        if normal @ (right.mean(axis=0)-left.mean(axis=0)) < 0:
            normal = -normal
        groups.extend([np.arctan2(normal[1], normal[0]), np.median(left @ normal), np.median(right @ normal)])
    return np.array(groups)


def curb_error(params, sides, ground):
    angles = params[np.take(ROAD_LINE_ANGLE_COLUMNS, sides)]
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    offsets = params[np.take(ROAD_LINE_OFFSET_COLUMNS, sides)]
    return np.einsum('ij,ij->i', ground, normals)-offsets


def planar_projection(poses, rays, derivatives=False):
    """Intersect calibrated rays with the ground and optionally differentiate the pose."""
    p = poses
    basis = plane_basis(p[:, 4], p[:, 5])
    z = np.einsum('nij,nj->ni', basis, rays)
    safe_depth = np.maximum(z[:, 2], .13)
    xy = z[:, :2]/safe_depth[:, None]
    c = np.cos(p[:, 2])*np.exp(p[:, 3])
    s = np.sin(p[:, 2])*np.exp(p[:, 3])
    similarity = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    offsets = np.einsum('nij,nj->ni', similarity, xy)
    points = p[:, :2]+offsets
    if not derivatives:
        return points
    jac = np.zeros((len(p), 2, 6))
    jac[:, 0, 0] = jac[:, 1, 1] = 1
    jac[:, 0, 2] = -offsets[:, 1]
    jac[:, 1, 2] = offsets[:, 0]
    jac[:, :, 3] = offsets
    pitch_delta = np.column_stack((np.zeros(len(p)), z[:, 2], -z[:, 1]))
    roll_delta = np.column_stack((-np.cos(p[:, 5])*rays[:, 0]-np.sin(p[:, 5])*rays[:, 1],
                                  -np.sin(p[:, 4])*z[:, 0], -np.cos(p[:, 4])*z[:, 0]))
    for axis, delta in enumerate((pitch_delta, roll_delta), 4):
        depth_delta = delta[:, 2]*(z[:, 2] > .13)
        diff = (delta[:, :2]-xy*depth_delta[:, None])/safe_depth[:, None]
        jac[:, :, axis] = np.einsum('nij,nj->ni', similarity, diff)
    return points, jac


def refine_curb_geometry(frames, K, poses, edges, sections, crossings=()):
    """Keep established image correspondences while making supported straight segments coherent."""
    invK = np.linalg.inv(K)
    planes = {i: plane_h(p) for i, p in poses.items()}
    image_to_ground = {i: H@invK for i, H in planes.items()}
    anchors = []
    held = []
    ties = []
    for i, j, a, b, _, _ in crossings:
        p, q = points_h(image_to_ground[i], a), points_h(image_to_ground[j], b)
        ties.append((np.full(len(p), i), np.full(len(p), j), p, q, np.full(len(p), 3.5)))
    for edge in edges:
        i, j = edge.i, edge.j
        a = points_h(planes[i], edge.left)
        b = points_h(planes[j], edge.right)
        H = np.linalg.solve(image_to_ground[j], image_to_ground[i])
        forward = np.linalg.norm(points_h(H, edge.held_left)-edge.held_right, axis=1)
        reliable = np.isfinite(forward) & (forward < 5.)
        if np.any(reliable):
            held.append((i, j, edge.held_left[reliable], edge.held_right[reliable], forward[reliable]))
        finite = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        chosen = np.flatnonzero(finite & (np.linalg.norm(a-b, axis=1)<.16))[:12]
        if len(chosen):
            weight = 2. if edge.kind == 'loop_closure' else 1.
            anchors.append((np.full(len(chosen), i), np.full(len(chosen), j), a[chosen], b[chosen],
                            np.full(len(chosen), weight)))

    def check(proposed):
        if crossings:
            # A coarse correction is only an initializer. The joint bundle validates the result.
            return True, {}
        if not held:
            return False, {'points': 0}
        transforms = {i: plane_h(p)@invK for i, p in proposed.items()}
        before, after = [], []
        for i, j, a, b, original in held:
            H = np.linalg.solve(transforms[j], transforms[i])
            before.extend(original)
            after.extend(np.linalg.norm(points_h(H, a)-b, axis=1))
        prior = np.asarray(np.percentile(before, [50, 90]))
        final = np.asarray(np.percentile(after, [50, 90]))
        allowed = np.maximum(prior*[1.28, 1.20], prior+[.23, .40])
        metrics = {'points': len(before), 'before_median_p90_px': prior.tolist(), 'after_median_p90_px': final.tolist()}
        accepted = bool(np.all(final <= allowed))
        return accepted, metrics

    return refine_straight_sections(frames, poses, sections, anchors, check, ties)


def fit_opposite_passes(frames, K, baseline, warm, edges, sections, crossings, independent=False):
    from .registration.road_bundle import bundle_passes
    from .registration.road_refine import line_targets

    invK = np.linalg.inv(K)
    ids = sorted(baseline)
    indices = {i: j for j, i in enumerate(ids)}
    reference = {i: plane_h(p)@invK for i, p in baseline.items()}
    groups, local_test, cross_test, headings = [], [], [], []

    def append(i, j, left, right, weight):
        groups.append((np.full(len(left), indices[i]), np.full(len(left), indices[j]),
                       np.column_stack((left, np.ones(len(left)))), np.column_stack((right, np.ones(len(right)))),
                       np.full(len(left), weight)))

    for e in edges:
        append(e.i, e.j, e.left, e.right, 1.35 if e.kind == 'loop_closure' else 1.)
        H = np.linalg.solve(reference[e.j], reference[e.i])
        error = np.linalg.norm(points_h(H, e.held_left)-e.held_right, axis=1)
        usable = np.isfinite(error) & (error < 5.)
        if np.any(usable):
            local_test.append((e.i, e.j, e.held_left[usable], e.held_right[usable], error[usable]))

    # Hold out whole query frames as well as within-pair keypoints.
    by_time = sorted({i for i, *_ in crossings})
    reserve = set(by_time[2::5])
    degrees = {i: sum(item[0] == i for item in crossings) for i in by_time}
    shifts = []
    for i, j, a, b, h, k in crossings:
        cross_test.append((i, j, h, k))
        if i not in reserve:
            if independent:
                delta = points_h(reference[i], a)-points_h(reference[j], b)
                shifts.append(np.linalg.norm(np.median(delta, axis=0)))
            append(i, j, points_h(invK, a), points_h(invK, b), 2.2/np.sqrt(degrees[i]))
    if not local_test or len(reserve) < 2:
        return baseline, {'applied': False, 'reason': 'insufficient_image_holdout'}

    training, held_lines = [], []
    for s in sections:
        fid = s['indices']
        withheld = np.isin(fid, np.unique(fid)[2::5])
        pts = np.asarray(s['pixels'])
        xy = np.vstack([points_h(reference[i], x[None]) for i, x in zip(fid[~withheld], pts[~withheld])])
        if independent:
            # A detector may switch between neighbouring stripes. Only trust
            # a line already well localized in the training part of its pass.
            normal = np.linalg.svd(xy-xy.mean(axis=0), full_matrices=False)[2][-1]
            offsets = xy@normal
            if np.percentile(abs(offsets-np.median(offsets)), 90) > .15:
                continue
        training.append({**s, 'indices': fid[~withheld], 'pixels': pts[~withheld], 'points': xy})
        held_lines.append((fid[withheld], pts[withheld]))
    if training:
        angle, offset, family = line_targets(training)
        line_i = np.concatenate([np.array([indices[i] for i in s['indices']]) for s in training])
        line_rays = np.column_stack((points_h(invK, np.vstack([s['pixels'] for s in training])), np.ones(len(line_i))))
        line_group = np.repeat(np.arange(len(training)), [len(s['pixels']) for s in training])
        lines = line_i, line_rays, line_group, family[line_group], angle, offset
    else:
        angle, offset, family = np.empty(0), np.empty(0), np.empty(0, int)
        lines = family, np.empty((0, 3)), family, family, angle, offset
    for i, j in zip(ids, ids[1:]):
        a, b = frames[i], frames[j]
        if a.imu_heading is not None and b.imu_heading is not None and b.t-a.t < .52:
            headings.append((indices[i], indices[j], b.imu_heading-a.imu_heading))
    hl, hr, delta = map(np.asarray, zip(*headings)) if headings else (np.empty(0),)*3
    drift = min(6., 1.5*float(np.percentile(shifts, 95))) if shifts else 0.
    proposed, fitted, report = bundle_passes(np.asarray([warm[i] for i in ids]), np.asarray([baseline[i] for i in ids]),
        tuple(map(np.concatenate, zip(*groups))), lines, (hl.astype(int), hr.astype(int), delta),
        np.diag(K)[:2], planar_projection, plane_basis, drift=drift)
    if independent:
        report.update(search='independent_pass_axes', drift_allowance_ground_units=drift,
                      stable_lines=len(training), excluded_lines=len(sections)-len(training))
    corrected = dict(zip(ids, proposed))
    projected = {i: plane_h(p)@invK for i, p in corrected.items()}

    def crossing_error(transforms):
        return np.concatenate([np.linalg.norm(points_h(transforms[i], a)-points_h(transforms[j], b), axis=1)
                               for i, j, a, b in cross_test if i in reserve])

    def curb_rms(transforms, normals, widths):
        return np.asarray([np.sqrt(np.mean((np.vstack([points_h(transforms[i], p[None])
                          for i, p in zip(fid, pts)]) @ normals[j]-widths[j])**2))
                          for j, (fid, pts) in enumerate(held_lines)])

    before, after = (np.percentile(crossing_error(h), [50, 90]) for h in (reference, projected))
    first = np.percentile(np.concatenate([r for *_, r in local_test]), [50, 90])
    last = np.percentile(np.concatenate([np.linalg.norm(points_h(np.linalg.solve(projected[j], projected[i]), a)-b, axis=1)
                                        for i, j, a, b, _ in local_test]), [50, 90])
    c0 = curb_rms(reference, np.column_stack((np.cos(angle), np.sin(angle)))[family], offset)
    solved_angles = fitted[:len(angle)][family]
    c1 = curb_rms(projected, np.column_stack((np.cos(solved_angles), np.sin(solved_angles))), fitted[len(angle):])
    accepted = (np.all(after < before*.30) and after[0] < .08 and after[1] < .20 and
                np.all(last < first+[.45, .80]) and np.all(c1 < c0*1.35+.018))
    report.update(applied=bool(accepted), frame_pairs=len(crossings), held_out_query_frames=len(reserve),
                  held_out_query_frame_numbers=[frames[i].number for i in sorted(reserve)],
                  held_out_cross_pass_median_p90_ground_units=dict(before=before.tolist(), after=after.tolist()),
                  local_holdout_median_p90_working_px=dict(before=first.tolist(), after=last.tolist()),
                  curb_holdout_rms_ground_units=dict(before=c0.tolist(), after=c1.tolist()))
    return (corrected if accepted else baseline), report


def refine_automatic_geometry(frames, K, poses, edges, sections, valid=None, source_colors=None):
    from .registration.road_crossing import find_cross_heading_matches, find_return_matches

    crossings = find_cross_heading_matches(frames, poses, K, plane_h, sections)
    adjusted, evaluation = refine_curb_geometry(frames, K, poses, edges, sections)
    if crossings:
        withheld = set(sorted({i for i, *_ in crossings})[2::5])
        warm, _ = refine_curb_geometry(frames, K, poses, edges, sections,
                                       [item for item in crossings if item[0] not in withheld])
        adjusted, evaluation['opposite_pass_bundle'] = fit_opposite_passes(frames, K, adjusted, warm, edges, sections, crossings)
        if not evaluation['opposite_pass_bundle']['applied']:
            crossings = []
    if not crossings:
        crossings = find_return_matches(frames, poses, K, plane_h)
        if crossings:
            adjusted, result = fit_opposite_passes(frames, K, adjusted, adjusted, edges, sections,
                                                   crossings, independent=True)
            if 'opposite_pass_bundle' in evaluation:
                result['previous_attempt'] = evaluation['opposite_pass_bundle']
            evaluation['opposite_pass_bundle'] = result
            if not result['applied']:
                crossings = []
    if valid is not None:
        adjusted, turn_report = refine_turn_geometry(frames, K, adjusted, edges, crossings, valid)
        if turn_report:
            evaluation['turn_geometry'] = turn_report
        adjusted, overlap = refine_turn_overlap(frames, K, adjusted, edges, crossings, valid, sections, source_colors)
        if overlap:
            evaluation['turn_overlap'] = overlap
        if turn_report:
            from .registration.road_passes import refine_passes
            adjusted, evaluation['pass_alignment'] = refine_passes(frames, K, adjusted, edges, valid)
            from .registration.road_corridor import refine_corridor
            from .registration.road_boundaries import refine_boundaries
            evidence = []
            adjusted, evaluation['corridor'] = refine_corridor(
                frames, K, adjusted, edges, valid, source_colors, evidence)
            adjusted = recheck_turn_contacts(frames, K, adjusted, edges, valid, source_colors, evaluation)
            adjusted = refine_boundaries(frames, K, adjusted, edges, valid, source_colors, sections,
                                         evaluation, evidence)
    return adjusted, evaluation


def initialize_temporal_graph(frames, K, temporal_tracks):
    invK=np.linalg.inv(K)
    automatic = temporal_tracks is not None
    edges=[]
    initial=np.zeros((len(frames),6))
    initial[:,4:]=[f.prior for f in frames]
    seen={0}
    def temporal_edge(i,j):
        tracks = temporal_tracks.get((i, j)) if temporal_tracks is not None else None
        found = verify_matches(*tracks, strict=False) if tracks is not None else None
        method = 'frame-by-frame optical flow'
        if found is None:
            found = match(frames[i], frames[j], strict=False)
            method = 'SIFT'
        if found is None:
            return None
        p,q,hp,hq,n=found
        return Edge(i,j,points_h(invK,p),points_h(invK,q),hp,hq,n,'temporal',method)
    # Similarity fit in rectified ground coordinates initializes each camera pose.
    for j in range(1,len(frames)):
        candidates=[i for i in range(max(0,j-5),j) if i in seen]
        candidates.sort(reverse=True)
        new=[]
        for i in candidates:
            if len(new)>=2 or (new and i<j-3):
                break
            e=temporal_edge(i,j)
            if e is not None:
                new.append(e)
        if not new:
            continue
        for e in new:
            q=points_h(plane_h(initial[j]),e.right)
            p=points_h(plane_h(initial[e.i]),e.left)
            A,ok=cv.estimateAffinePartial2D(q,p,method=cv.RANSAC,ransacReprojThreshold=.038)
            if A is None or ok.sum()<10:
                continue
            scale=np.linalg.norm(A[:,0])
            if not .5 < scale/np.exp(initial[e.i,3]) < 2:
                continue
            yaw = np.arctan2(A[1,0],A[0,0])
            if automatic and frames[e.i].imu_heading is not None and frames[j].imu_heading is not None:
                imu_delta = frames[j].imu_heading-frames[e.i].imu_heading
                disagreement = yaw-initial[e.i, 2]-imu_delta
                if abs(np.arctan2(np.sin(disagreement), np.cos(disagreement))) > .55:
                    continue
            log_height = np.log(scale)
            if automatic:
                # Tilt and weak texture can bias each scale ratio. Start near a single reference scale.
                log_height = np.clip(.93*log_height, -.62, .62)
            initial[j,:4]=[A[0,2],A[1,2],yaw,log_height]
            seen.add(j);edges.extend(new);break
    return initial, seen, edges


def solve_graph(frames,K,review=None,temporal_tracks=None,valid=None,initial_graph=None,source_colors=None):
    invK = np.linalg.inv(K)
    automatic = temporal_tracks is not None
    initial, seen, temporal_edges = (initialize_temporal_graph(frames, K, temporal_tracks)
                                     if initial_graph is None else initial_graph)
    edges = list(temporal_edges)
    if len(seen)<2:
        raise ValueError('No connected ground-feature tracks.')

    def revisit_edge(i, j):
        found = match(frames[i], frames[j], strict=True)
        if found is None:
            return None
        a, b, ha, hb, count = found
        return Edge(i, j, points_h(invK, a), points_h(invK, b), ha, hb, count, 'revisit', 'SIFT')
    # Long-range search uses initial map centre distances. Reused floor texture must
    # survive a descriptor ratio check, separate held-out matches and pose agreement.
    trajectories=[]
    centres=np.array([[K[0,0]*0+WORK_WIDTH*.28,frames[0].gray.shape[0]*.5]])
    for j in range(len(frames)):
        trajectories.append(points_h(plane_h(initial[j])@invK,centres)[0])
    trajectories=np.array(trajectories)
    count=0
    queries = []
    for j in sorted(seen):
        candidates=np.array([i for i in seen if i<j and frames[j].t-frames[i].t>.8],int)
        if not len(candidates):
            continue
        distance=np.linalg.norm(trajectories[candidates]-trajectories[j],axis=1)
        selected=[]
        for pos in np.argsort(distance):
            i=int(candidates[pos])
            if distance[pos]>2.2*np.exp(initial[j,3]) or len(selected)>=3:
                break
            if any(abs(frames[i].t-frames[k].t)<.6 for k in selected):
                continue
            selected.append(i)
            queries.append((i, j))
    # Each match has its own matcher. Consume in acquisition order so the
    # constraint order and the sparse solve stay independent of scheduling.
    with ThreadPoolExecutor(max_workers=worker_count()) as pool:
        results = pool.map(lambda pair: revisit_edge(*pair), queries)
        for (i, j), e in zip(queries, results):
            if e:
                a=points_h(plane_h(initial[i]),e.left)
                b=points_h(plane_h(initial[j]),e.right)
                if np.median(np.linalg.norm(a-b,axis=1))<.35*np.exp(initial[j,3]):
                    edges.append(e);count+=1
    if automatic:
        print(f'Checking distant pavement matches in {len(seen)} connected views',flush=True)
        ground_homographies = [plane_basis(*f.prior)@invK for f in frames]
        candidates = find_revisits(frames, sorted(seen), ground_homographies, verify_matches)
        for i, j, found in candidates:
            p, q, hp, hq, n = found
            # A weak single match against repetitive paving needs corroboration from another frame pair.
            confirmed = any(a != i and b != j and abs(frames[a].t-frames[i].t) < 2.0
                            and abs(frames[b].t-frames[j].t) < 2.0 for a, b, _ in candidates)
            if n < 65 and not confirmed:
                continue
            edges.append(Edge(i, j, points_h(invK, p), points_h(invK, q), hp, hq, n,
                              'loop_closure', 'rectified SIFT and independent texture verification'))
    loop_count = sum(e.kind == 'loop_closure' for e in edges)
    print(f'Connected keyframes {len(seen)}/{len(frames)}, constraints {len(edges)}, '
          f'near revisits {count}, distant closures {loop_count}',flush=True)
    ids=sorted(seen);idx={v:i for i,v in enumerate(ids)}
    params=initial[ids].copy()
    # Work in periodic sin/cos so initialization may cross +/-pi.
    ixs=np.concatenate([np.full(len(e.left),idx[e.i]) for e in edges])
    jxs=np.concatenate([np.full(len(e.right),idx[e.j]) for e in edges])
    a=np.concatenate([np.c_[e.left,np.ones(len(e.left))] for e in edges])
    b=np.concatenate([np.c_[e.right,np.ones(len(e.right))] for e in edges])
    priors=params[:,4:].copy()
    pair_weight = None
    heading_left, heading_right, heading_delta = [], [], []
    height_weight = .18 if automatic else .025
    if automatic:
        pair_weight = np.concatenate([np.full(len(e.left), 3.5 if e.kind == 'loop_closure' else 1.) for e in edges])
        # Far rays amplify small pixel deviations in the plane. Weight by their image-plane sensitivity.
        a_depth = np.einsum('ij,ij->i', plane_basis(priors[ixs, 0], priors[ixs, 1])[:, 2, :], a)
        b_depth = np.einsum('ij,ij->i', plane_basis(priors[jxs, 0], priors[jxs, 1])[:, 2, :], b)
        pair_weight *= np.clip((a_depth*b_depth).clip(0)**.5, .20, 1.2)
        for a_id, b_id in zip(ids, ids[1:]):
            first, second = frames[a_id], frames[b_id]
            if first.imu_heading is not None and second.imu_heading is not None and second.t-first.t < .52:
                heading_left.append(idx[a_id])
                heading_right.append(idx[b_id])
                heading_delta.append(second.imu_heading-first.imu_heading)
    heading_left = np.array(heading_left, dtype=int)
    heading_right = np.array(heading_right, dtype=int)
    heading_delta = np.array(heading_delta)
    heading_weight = .24
    def projected(poses,indices,rays):
        p=poses[indices]
        m=plane_basis(p[:,4],p[:,5])
        z=np.einsum('nij,nj->ni',m,rays)
        denom=z[:,2]
        xy=z[:,:2]/np.maximum(denom,.13)[:,None]
        c,s=np.cos(p[:,2]),np.sin(p[:,2])
        return p[:,:2]+np.exp(p[:,3,None])*np.c_[c*xy[:,0]-s*xy[:,1],s*xy[:,0]+c*xy[:,1]]

    curb = curb_observations(frames, ids, K, review)
    if curb is not None:
        curb_frames, curb_sides, curb_rays, held = curb
        train = ~held
        # Fit the two families of observed curbs, without assuming the camera walked a straight line.
        train_sides = curb_sides[train]
        train_poses, train_rays = curb_frames[train], curb_rays[train]
        train_points = planar_projection(params[train_poses], train_rays)
        curb_init = fit_curbs(train_points, train_sides)
        joint_points = train_points[train_sides == 4]
        if len(joint_points):
            first_normal = [np.cos(curb_init[0]), np.sin(curb_init[0])]
            curb_init = np.r_[curb_init, np.median(joint_points @ first_normal)]
        angle_columns = np.take(ROAD_LINE_ANGLE_COLUMNS, train_sides)
        offset_columns = np.take(ROAD_LINE_OFFSET_COLUMNS, train_sides)
        line_weight = np.where(train_sides == 4, 3.2, .8)
    else:
        curb_init = np.empty(0)
    pose_size = params.size - 4

    def motion_error(v):
        return v[heading_right, 2]-v[heading_left, 2]-heading_delta

    def scale_weights(v):
        return pair_weight*np.exp(-.5*(v[ixs, 3]+v[jxs, 3]))

    def residual(x):
        v=np.r_[params[0,:4],x[:pose_size]].reshape(-1,6)
        if curb is None and not automatic:
            err=projected(v,ixs,a)-projected(v,jxs,b)
        else:
            err=planar_projection(v[ixs],a)-planar_projection(v[jxs],b)
        if automatic:
            err *= scale_weights(v)[:, None]
        # IMU tilt prior, weak relative height prior; absolute scale remains unknown.
        basic = np.r_[err.ravel(),((v[:,4:]-priors)*.19).ravel(),v[:,3]*height_weight,
                      2*heading_weight*np.sin(motion_error(v)/2)]
        if curb is None:
            return basic
        points = planar_projection(v[train_poses], train_rays)
        return np.r_[basic, line_weight*curb_error(x[pose_size:], train_sides, points)]
    n, k = len(a), len(ids)
    row_count = 2*n+3*k
    use_analytic = curb is not None or temporal_tracks is not None
    pattern = None
    if use_analytic:
        point_rows = np.repeat(np.arange(2*n), 6)
        point_cols = [np.tile(indices[:, None]*6+np.arange(6), (1, 2)).ravel() for indices in (ixs, jxs)]
        prior_rows = 2*n+np.arange(3*k)
        prior_cols = np.r_[np.column_stack((6*np.arange(k)+4, 6*np.arange(k)+5)).ravel(), 6*np.arange(k)+3]
        jac_rows = np.r_[point_rows, point_rows, prior_rows]
        jac_cols = np.r_[*point_cols, prior_cols]
        if automatic:
            heading_rows = row_count+np.arange(len(heading_delta))
            jac_rows = np.r_[jac_rows, heading_rows, heading_rows]
            jac_cols = np.r_[jac_cols, 6*heading_left+2, 6*heading_right+2]
            row_count += len(heading_rows)
        if curb is not None:
            line_rows = row_count+np.arange(len(train_sides))
            jac_rows = np.r_[jac_rows, np.repeat(line_rows, 6), line_rows, line_rows]
            jac_cols = np.r_[jac_cols, (6*train_poses[:, None]+np.arange(6)).ravel(),
                             6*k+angle_columns, 6*k+offset_columns]
            row_count += len(line_rows)
        jac_shape = (row_count, 6*k+len(curb_init))

        def jacobian(x):
            v = np.r_[params[0, :4], x[:pose_size]].reshape(-1, 6)
            a_xy, left = planar_projection(v[ixs], a, derivatives=True)
            b_xy, right = planar_projection(v[jxs], b, derivatives=True)
            right = -right
            heading_jac = np.empty(0)
            if automatic:
                weights = scale_weights(v)
                height_grad = -.5*((a_xy-b_xy)*weights[:, None])
                left *= weights[:, None, None]
                right *= weights[:, None, None]
                left[:, :, 3] += height_grad
                right[:, :, 3] += height_grad
                heading_jac = heading_weight*np.cos(motion_error(v)/2)
            values = np.r_[left.ravel(), right.ravel(), np.full(2*k, .19), np.full(k, height_weight),
                           -heading_jac, heading_jac]
            if curb is not None:
                ground, line_pose = planar_projection(v[train_poses], train_rays, derivatives=True)
                theta = x[pose_size:][angle_columns]
                normal = np.column_stack((np.cos(theta), np.sin(theta)))
                line_xy = np.einsum('ni,nij->nj', normal, line_pose) * line_weight[:, None]
                line_angle = np.sum(ground*np.column_stack((-normal[:, 1], normal[:, 0])), axis=1)*line_weight
                values = np.r_[values, line_xy.ravel(), line_angle, -line_weight]
            return coo_matrix((values, (jac_rows, jac_cols)), shape=jac_shape).tocsr()[:, 4:]
    else:
        rows, cols = [], []
        for ax in range(2):
            rr = 2*np.arange(n)+ax
            for j in range(6):
                for indices in (ixs, jxs):
                    rows.extend(rr); cols.extend(indices*6+j)
            rows.extend(2*n+2*np.arange(k)+ax); cols.extend(6*np.arange(k)+4+ax)
        rows.extend(2*n+2*k+np.arange(k)); cols.extend(6*np.arange(k)+3)
        pattern = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(row_count, 6*k)).tocsr()[:, 4:]
    # Match errors are measured in reference-camera heights.
    flat=params.ravel()[4:].copy()
    low=np.full(params.shape,-np.inf);high=-low
    low[:,3]=-.65 if automatic else -1.
    high[:,3]=.65 if automatic else 1.
    low[:,4:]=priors-.5;high[:,4:]=priors+.5
    flat=np.clip(flat,low.ravel()[4:]+1e-6,high.ravel()[4:]-1e-6)
    derivative = jacobian if use_analytic else '2-point'
    result=least_squares(residual,np.r_[flat,curb_init],jac=derivative,jac_sparsity=pattern,loss='soft_l1',f_scale=.004,
                         bounds=(np.r_[low.ravel()[4:],np.full(len(curb_init),-np.inf)],
                                 np.r_[high.ravel()[4:],np.full(len(curb_init),np.inf)]),x_scale='jac',
                         max_nfev=190 if curb is not None else (105 if automatic else 65),ftol=2e-5,xtol=1e-7)
    params=np.r_[params[0,:4],result.x[:pose_size]].reshape(-1,6)
    poses={i:p for i,p in zip(ids,params)}
    fit = dict(nfev=result.nfev,status=int(result.status),message=result.message)
    if automatic:
        from .registration.road_geometry import detect_straight_sections

        sections = detect_straight_sections(frames, poses, K, plane_h)
        poses, fit['automatic_curb_refinement'] = refine_automatic_geometry(
            frames, K, poses, edges, sections, valid, source_colors)
    Hs={i:plane_h(p)@invK for i,p in poses.items()}
    checked=check_edges(frames, Hs, edges)
    if curb is not None:
        curb_params = result.x[pose_size:]
        points = projected(params, curb_frames[held], curb_rays[held])
        held_sides = curb_sides[held]
        error = np.abs(curb_error(curb_params, held_sides, points))*PIXELS_PER_HEIGHT
        fit['curbs'] = dict(parameters=curb_params[:6].reshape(2, 3).tolist())
        for name, accepted in [('held_out', held_sides < 4), ('pavement_joint_held_out', held_sides == 4)]:
            if np.any(accepted):
                fit['curbs'][name] = dict(points=int(accepted.sum()),
                                          median_png_px=float(np.median(error[accepted])),
                                          p90_png_px=float(np.percentile(error[accepted], 90)))
    return Hs,poses,checked,fit


def check_edges(frames, Hs, edges):
    checked=[]
    for e in edges:
        H=np.linalg.solve(Hs[e.j],Hs[e.i])
        err=np.linalg.norm(points_h(H,e.held_left)-e.held_right,axis=1)
        checked.append(dict(a=frames[e.i].number,b=frames[e.j].number,kind=e.kind,
                            method=e.method,
                            training_inliers=e.inliers,held_out_count=len(err),
                            held_out_within_3px=int((err<3).sum()),
                            held_out_median_px=round(float(np.median(err)),3)))
    return checked


def motion_events(frames, poses, checked_edges):
    registered = sorted(poses)
    timed = [i for i in registered if frames[i].imu_heading is not None]
    turns = []
    if len(timed) >= 6 and frames[timed[-1]].t-frames[timed[0]].t >= .5:
        t = np.array([frames[i].t for i in timed])
        yaw = np.array([frames[i].imu_heading for i in timed])
        visual = np.unwrap([poses[i][2] for i in timed])
        xy = np.array([poses[i][:2] for i in timed])
        tt = np.arange(t[0], t[-1], .1)
        yy = np.interp(tt, t, yaw)
        smooth = np.convolve(np.pad(yy, (2, 2), mode='edge'), np.ones(5)/5, mode='valid')
        active = np.flatnonzero(np.abs(np.gradient(smooth, .1)) > np.deg2rad(10))
        for interval in np.split(active, np.flatnonzero(np.diff(active) > 8)+1):
            if not len(interval):
                continue
            start = max(tt[0], tt[interval[0]]-.20)
            end = min(tt[-1], tt[interval[-1]]+.20)
            angle = float(np.rad2deg(np.diff(np.interp([start, end], t, yaw))[0]))
            visual_delta = float(np.rad2deg(np.diff(np.interp([start, end], t, visual))[0]))
            points = np.column_stack([np.interp([start-1.35, start-.20, end+.20, end+1.35], t, c) for c in xy.T])
            entry, exit_course = points[1]-points[0], points[3]-points[2]
            course_change = None
            if min(np.linalg.norm(entry), np.linalg.norm(exit_course)) >= .18:
                cross = entry[0]*exit_course[1]-entry[1]*exit_course[0]
                course_change = float(np.rad2deg(np.arctan2(cross, entry @ exit_course)))
            # A smaller turn needs agreement in the recorded yaw, visual yaw and trajectory.
            corroborated = (course_change is not None and abs(course_change) >= 16 and abs(visual_delta) >= 10
                            and abs(angle) >= 8 and np.sign(angle) == np.sign(visual_delta) == np.sign(course_change))
            if abs(angle) < 32 and not corroborated:
                continue
            kind = 'camera_rotation'
            if corroborated or (course_change is not None and abs(course_change) >= 22):
                kind = 'u_turn' if abs(angle) >= 140 and abs(course_change) >= 128 else 'turn'
            turns.append(dict(kind=kind, start_frame=frames[timed[int(np.argmin(abs(t-start)))]].number,
                              end_frame=frames[timed[int(np.argmin(abs(t-end)))]].number,
                              start_seconds=round(float(start), 3), end_seconds=round(float(end), 3),
                              imu_heading_change_deg=round(angle, 1), visual_heading_change_deg=round(visual_delta, 1),
                              course_change_deg=None if course_change is None else round(course_change, 1)))
    closure_edges = [edge for edge in checked_edges if edge['kind'] == 'loop_closure'
                     and edge['held_out_median_px'] <= 4.0
                     and edge['held_out_within_3px'] >= edge['held_out_count']*.5]
    return dict(turns=turns, verified_distant_links=[dict(from_frame=e['a'], to_frame=e['b'],
                                                        held_out_median_px=e['held_out_median_px']) for e in closure_edges])


def in_turn(time, turns):
    return any(turn['start_seconds']-.7 <= time <= turn['end_seconds']+.7 for turn in turns)


def turn_image_links(i, j, views, regions, seeds, transforms):
    warp = np.linalg.solve(transforms[i], transforms[j])
    size = views[i].shape[::-1]
    usable = cv.warpPerspective(regions[j], warp, size, flags=cv.INTER_NEAREST)
    x, y = np.rint(seeds[i]).astype(int).T
    points = seeds[i][usable[y, x] != 0]
    if len(points) < 28:
        return None
    aligned = cv.warpPerspective(views[j], warp, size)
    tracks = step_tracks(views[i], aligned, [(i, points, points)], usable)
    if not tracks:
        return None
    _, a, b = tracks[0]
    return verify_matches(a, points_h(np.linalg.inv(warp), b), strict=True)


def refine_turn_geometry(frames, K, poses, edges, crossings, valid):
    """Check local scale and tilt against longer image baselines around detected turns."""
    turns = [e for e in motion_events(frames, poses, [])['turns'] if e['kind'] != 'camera_rotation']
    if not turns:
        return poses, {}
    window = [i for i in sorted(poses) if any(turn['start_seconds']-5 <= frames[i].t <= turn['end_seconds']+5
                                             for turn in turns)]
    invK = np.linalg.inv(K)
    Hs = {i: plane_h(pose)@invK for i, pose in poses.items()}
    sample = []
    for i in window:
        if not sample or frames[i].t-frames[sample[-1]].t >= .15:
            sample.append(i)
    y, x = np.ogrid[:valid.shape[0], :valid.shape[1]]
    views = {i: cv.GaussianBlur(frames[i].gray, (5, 5), .85) for i in sample}
    regions = {i: ground_mask(valid, (x, y), Hs[i][2], .36) for i in sample}
    seeds = {i: feature_seeds(views[i], regions[i]) for i in sample}
    long_links = []
    for j in sample:
        nearby = [i for i in sample if .16 <= frames[j].t-frames[i].t <= 1.0]
        opposite = [i for i in sample if frames[j].t-frames[i].t >= .9
                    and np.cos(poses[i][2]-poses[j][2]) < -.72
                    and np.linalg.norm(poses[i][:2]-poses[j][:2]) < 3.5]
        opposite.sort(key=lambda i: np.linalg.norm(poses[i][:2]-poses[j][:2]))
        for i in nearby+opposite[:3]:
            match = turn_image_links(i, j, views, regions, seeds, Hs)
            if match is not None:
                _, _, a, b = match[:4]
                error = np.linalg.norm(points_h(np.linalg.solve(Hs[j], Hs[i]), a)-b, axis=1)
                if np.median(error) <= 7.:
                    long_links.append((i, j, *match[:4]))
    adjusted, report = fit_turn_links(K, poses, Hs, edges, crossings, window, long_links)
    refined, surface = refine_traversed_surface(frames, K, adjusted, edges, crossings, valid, turns)
    if surface:
        report['traversed_surface'] = surface
    return refined, report


def refine_traversed_surface(frames, K, poses, edges, crossings, valid, turns):
    """Use texture near the travelled ground to reduce leverage from higher surfaces."""
    def within(i, margin):
        return any(turn['start_seconds']-margin <= frames[i].t <= turn['end_seconds']+margin for turn in turns)

    nearby = [i for i in sorted(poses) if within(i, 8.5)]
    if len(nearby) < 16:
        return poses, {}
    xy = np.array([poses[i][:2] for i in nearby])
    path_times = np.array([frames[i].t for i in nearby])
    extent = np.ptp(xy, axis=0)+2
    scale = min(90., np.sqrt(1_950_000/np.prod(extent)))
    lo = np.floor((xy.min(axis=0)-1)*scale).astype(int)
    size = np.ceil((xy.max(axis=0)+1)*scale).astype(int)-lo
    if np.prod(size, dtype=np.int64) > 2_000_000:
        return poses, {}
    to_raster = np.array([[scale, 0, -lo[0]], [0, scale, -lo[1]], [0, 0, 1.]])
    path = np.rint(points_h(to_raster, xy)).astype(np.int32)
    traversed = np.zeros(tuple(size[::-1]), np.uint8)
    breaks = np.flatnonzero((np.diff(path_times) > .55) | (np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1.2))+1
    for section in np.split(path, breaks):
        if len(section) > 1:
            cv.polylines(traversed, [section], False, 255, int(1.40*scale))
    sample = []
    for i in nearby:
        if not sample or frames[i].t-frames[sample[-1]].t >= .145:
            sample.append(i)
    invK = np.linalg.inv(K)
    Hs = {i: plane_h(pose)@invK for i, pose in poses.items()}
    height, width = valid.shape
    y, x = np.ogrid[:height, :width]
    views = {i: cv.GaussianBlur(frames[i].gray, (5, 5), .85) for i in sample}
    regions = {i: ground_mask(valid, (x, y), Hs[i][2], .33) &
               cv.warpPerspective(traversed, np.linalg.inv(to_raster@Hs[i]), (width, height), flags=cv.INTER_NEAREST)
               for i in sample}
    seeds = {i: feature_seeds(views[i], regions[i]) for i in sample}
    links = []
    for j in sample:
        for i in sample:
            if len(seeds[i]) < 28 or not .18 <= frames[j].t-frames[i].t <= 1.32:
                continue
            match = turn_image_links(i, j, views, regions, seeds, Hs)
            if match is not None:
                links.append((i, j, *match[:4]))
    window = [i for i in nearby if within(i, 6.)]
    return fit_turn_links(K, poses, Hs, edges, crossings, window, links, traversed_only=True)


def recheck_turn_contacts(frames, K, poses, edges, valid, source_colors, evaluation):
    """Re-evaluate paired contacts if a later cross-pass adjustment moved the road."""
    from .registration.road_geometry import detect_straight_sections
    from .registration.road_corridor import percentiles, temporal_error

    if (source_colors is None or not evaluation['pass_alignment']['applied']
            or evaluation['corridor']['applied']):
        return poses
    retry = set()
    for event in evaluation.get('turn_overlap', []):
        contact = event.get('curb_contact', {})
        if contact.get('tested_contacts', 0) >= 2 and not contact['applied']:
            retry.add(event['start_frame'])
    if not retry:
        return poses
    sections = detect_straight_sections(frames, poses, K, plane_h)
    if len(sections) < 2:
        return poses
    candidate, reports = refine_turn_overlap(frames, K, poses, edges, [], valid, sections, source_colors,
                                             retry_starts=retry)
    result = dict(applied=False, turns=reports)
    evaluation['turn_contact_recheck'] = result
    if not reports:
        return poses
    for event in reports:
        contact = event.get('curb_contact', {})
        if not contact.get('applied') or contact['tested_contacts'] < 2:
            return poses
        overlap = contact['turn_overlap_median_p90_ground_units']
        if not np.all(np.array(overlap['after']) < overlap['before']):
            return poses
    inverse = np.linalg.inv(K)
    transforms = [{i: plane_h(p)@inverse for i, p in values.items()} for values in (poses, candidate)]
    for kind in ('temporal', 'revisit', 'loop_closure'):
        group = [e for e in edges if e.kind == kind]
        if group:
            before, after = percentiles(transforms, group, temporal_error)
            result[kind+'_px'] = [before.tolist(), after.tolist()]
            if not np.all(after <= before+[.10, .25]):
                return poses
    result['applied'] = True
    return candidate


def refine_turn_overlap(frames, K, poses, edges, crossings, valid, sections=(), source_colors=None,
                        retry_starts=None):
    """Register repeated turn pavement using independent, rectified texture observations."""
    from .registration.road_bundle import bundle_passes
    from .registration.road_turn_overlap import find_turn_overlap

    turns = [event for event in motion_events(frames, poses, [])['turns'] if event['kind'] != 'camera_rotation']
    if retry_starts is not None:
        turns = [event for event in turns if event['start_frame'] in retry_starts]
    if not turns:
        return poses, []
    invK = np.linalg.inv(K)
    transforms = {i: plane_h(pose)@invK for i, pose in poses.items()}
    groups = find_turn_overlap(frames, poses, transforms, turns, valid, ground_mask, step_tracks, verify_matches)
    reserved_poses = {index for i, j, *_ in crossings for index in (i, j)}
    reports = []
    empty_int = np.empty(0, int)
    empty = np.empty(0)
    lines = (empty_int, np.empty((0, 3)), empty_int, empty_int, empty, empty)
    for turn, pairs in zip(turns, groups):
        active = {i for i in poses if turn['start_seconds']-9 <= frames[i].t <= turn['end_seconds']+9}
        active -= reserved_poses
        pairs = [q for q in pairs if q.first in active or q.second in active]
        targets = sorted({q.second for q in pairs})
        reserve = set(targets[1::4])
        report = dict(start_frame=turn['start_frame'], end_frame=turn['end_frame'],
                      applied=False, verified_pairs=len(pairs),
                      held_out_query_frames=[frames[i].number for i in sorted(reserve)])
        reports.append(report)
        local = [e for e in edges if e.i in active or e.j in active]
        training = [(q.first, q.second, points_h(invK, q.left), points_h(invK, q.right), .65)
                    for q in pairs if q.second not in reserve]
        for e in local:
            warp = np.linalg.solve(transforms[e.j]@K, transforms[e.i]@K)
            stable = np.linalg.norm((points_h(warp, e.left)-e.right)*np.diag(K)[:2], axis=1) < 5.
            if stable.sum() >= 8:
                training.append((e.i, e.j, e.left[stable], e.right[stable], 1.))
        test = [q for q in pairs if q.second in reserve]

        def alignment(homographies):
            return np.percentile(np.concatenate([
                np.linalg.norm(points_h(homographies[q.first], q.held_left)-
                               points_h(homographies[q.second], q.held_right), axis=1) for q in test]),
                                 [50, 90]) if test else np.zeros(2)

        local_before, checks = [], []
        for e in local:
            warp = np.linalg.solve(transforms[e.j], transforms[e.i])
            error = np.linalg.norm(points_h(warp, e.held_left)-e.held_right, axis=1)
            use = error < 5.
            local_before.extend(error[use])
            if np.any(use):
                checks.append((e.i, e.j, e.held_left[use], e.held_right[use]))
        if not local_before or not training:
            continue

        def temporal(homographies):
            return np.percentile(np.concatenate([
                np.linalg.norm(points_h(np.linalg.solve(homographies[j], homographies[i]), a)-b, axis=1)
                for i, j, a, b in checks]), [50, 90])

        if len(reserve) >= 4:
            ids = sorted({i for i, j, *_ in training} | {j for i, j, *_ in training})
            links, _ = turn_bundle_links(ids, training)
            previous = np.asarray([poses[i] for i in ids])
            updated, _, _ = bundle_passes(previous, previous, links, lines, (empty_int, empty_int, empty),
                                          np.diag(K)[:2], planar_projection, plane_basis,
                                          active_poses=np.isin(ids, list(active)), pose_prior=(13., 42., 42.))
            before = alignment(transforms)
            first = np.percentile(local_before, [50, 90])
            for fraction in (1., .75, .5):
                candidate = {**poses, **dict(zip(ids, previous+fraction*(updated-previous)))}
                projection = {**transforms, **{i: plane_h(candidate[i])@invK for i in ids}}
                after, last = alignment(projection), temporal(projection)
                accepted = (before[0] >= .012 and after[0] <= .82*before[0] and after[1] <= .95*before[1]
                            and np.all(last <= first+[.20, .35]))
                report.update(applied=bool(accepted), fixed_revisit_poses=len(reserved_poses),
                              held_out_overlap_median_p90_ground_units=dict(before=before.tolist(), after=after.tolist()),
                              temporal_holdout_median_p90_working_px=dict(before=first.tolist(), after=last.tolist()))
                if accepted:
                    poses, transforms = candidate, projection
                    break
        if sections and source_colors is not None:
            poses, transforms, report['curb_contact'] = refine_turn_curb_contacts(
                frames, K, poses, transforms, training, active, valid, sections, turn, source_colors, temporal, alignment)
    return poses, reports


def turn_bundle_links(ids, training):
    indices = {i: k for k, i in enumerate(ids)}
    links = [(np.full(len(a), indices[i]), np.full(len(b), indices[j]), np.c_[a, np.ones(len(a))],
              np.c_[b, np.ones(len(b))], np.full(len(a), weight)) for i, j, a, b, weight in training]
    return tuple(map(np.concatenate, zip(*links))), indices


def refine_turn_curb_contacts(frames, K, poses, transforms, training, active, valid, sections, turn,
                              source_colors, temporal, alignment):
    from .registration.road_bundle import bundle_passes
    from .registration.road_turn_curbs import common_station_error, find_turn_curbs

    tracks = find_turn_curbs(frames, poses, transforms, valid, sections, turn, source_colors)
    views, checks, angles, offsets = [], [], [], []
    for curb in tracks:
        withheld = curb.approach[1::3]
        keep = {trace.frame for trace in withheld}
        disagreement = common_station_error(curb, curb.approach, frames, poses, transforms, keep)
        if disagreement is None or disagreement[1] < .024:
            continue
        points = np.vstack([points_h(transforms[t.frame], t.pixels) for t in curb.anchor])
        normal = np.linalg.svd(points-points.mean(axis=0), full_matrices=False)[2][-1]
        offset = np.median(points@normal)
        if np.quantile(abs(points@normal-offset), .90) > .14:
            continue
        angles.append(np.arctan2(normal[1], normal[0]))
        offsets.append(offset)
        checks.append((curb, withheld, keep, disagreement, normal, offset))
        views.extend((len(checks)-1, t) for t in curb.anchor+curb.approach if t.frame not in keep)
    report = dict(applied=False, detected_contacts=len(tracks), tested_contacts=len(checks))
    if not checks:
        return poses, transforms, report
    ids = sorted({i for i, j, *_ in training} | {j for i, j, *_ in training} | {t.frame for _, t in views})
    links, indices = turn_bundle_links(ids, training)
    invK = np.linalg.inv(K)
    rays = points_h(invK, np.vstack([t.pixels for _, t in views]))
    group = np.repeat([group for group, _ in views], [len(t.pixels) for _, t in views])
    lines = (np.repeat([indices[t.frame] for _, t in views], [len(t.pixels) for _, t in views]),
             np.c_[rays, np.ones(len(rays))], group, group, np.asarray(angles), np.asarray(offsets))
    previous = np.array([poses[i] for i in ids])
    empty_int = np.empty(0, int)
    fixed = {t.frame for curb, *_ in checks for t in curb.anchor}
    updated, _, _ = bundle_passes(previous, previous, links, lines, (empty_int, empty_int, np.empty(0)),
                                  np.diag(K)[:2], planar_projection, plane_basis,
                                  active_poses=np.isin(ids, list(active-fixed)), pose_prior=(13., 42., 42.),
                                  line_weight=115.)
    near, cross = temporal(transforms), alignment(transforms)

    def straightness(projected):
        return np.asarray([np.percentile(abs(np.vstack([
            points_h(projected[t.frame], t.pixels) for t in held])@normal-offset), [50, 90])
                           for _, held, _, _, normal, offset in checks])

    straight_before = straightness(transforms)
    for fraction in (1., .75, .5):
        candidate = {**poses, **dict(zip(ids, previous+fraction*(updated-previous)))}
        projection = {**transforms, **{i: plane_h(candidate[i])@invK for i in ids}}
        local, overlap = temporal(projection), alignment(projection)
        straight_after = straightness(projection)
        shared_before = np.stack([before for _, _, _, before, _, _ in checks])
        result = [common_station_error(curb, curb.approach, frames, poses, projection, keep)
                  for curb, _, keep, *_ in checks]
        if any(row is None for row in result):
            continue
        shared_after = np.stack(result)
        accepted = (np.all(straight_after[:, 1] < .86*straight_before[:, 1]) and
                    np.all(shared_after <= shared_before+[.008, 0.]) and
                    np.mean(shared_after[:, 1]) < .94*np.mean(shared_before[:, 1]) and
                    np.all(local <= near+[.15, .30]) and np.all(overlap <= cross+[.004, .008]))
        report.update(applied=bool(accepted), held_out_curb_frames=[
            [frames[t.frame].number for t in held] for _, held, *_ in checks],
            held_out_straightness_median_p90_ground_units=dict(before=straight_before.tolist(), after=straight_after.tolist()),
            same_curb_overlap_median_p90_ground_units=dict(before=shared_before.tolist(), after=shared_after.tolist()),
            temporal_holdout_median_p90_working_px=dict(before=near.tolist(), after=local.tolist()),
            turn_overlap_median_p90_ground_units=dict(before=cross.tolist(), after=overlap.tolist()))
        if accepted:
            return candidate, projection, report
    return poses, transforms, report


def fit_turn_links(K, poses, Hs, edges, crossings, window, long_links, traversed_only=False):
    from .registration.road_bundle import bundle_passes

    invK = np.linalg.inv(K)
    revisit_anchors = {pose_id for i, j, *_ in crossings for pose_id in (i, j)}
    active = set(window)-revisit_anchors
    if traversed_only:
        long_links = [link for link in long_links if link[0] in active or link[1] in active]
    target_frames = sorted({j for _, j, *_ in long_links})
    withheld_frames = set(target_frames[(2 if traversed_only else 3)::5])
    if len(withheld_frames) < 5:
        return poses, {'applied': False, 'long_baseline_pairs': len(long_links), 'held_out_views': len(withheld_frames)}

    if not active:
        return poses, {'applied': False, 'reason': 'no_turn_poses_outside_cross_pass_anchors'}
    neighbours = [(e.i, e.j, e.left, e.right, e.held_left, e.held_right) for e in edges
                  if e.i in active or e.j in active]
    long_weight, local_weight = (4., 1.) if traversed_only else (2., .75)
    training = [(i, j, points_h(invK, a), points_h(invK, b), long_weight) for i, j, a, b, _, _ in long_links
                if j not in withheld_frames]
    training.extend((i, j, a, b, local_weight) for i, j, a, b, _, _ in neighbours)
    ids = sorted({i for i, j, *_ in training} | {j for i, j, *_ in training})
    index = {i: k for k, i in enumerate(ids)}
    data = [(np.full(len(a), index[i]), np.full(len(b), index[j]),
             np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))], np.full(len(a), weight))
            for i, j, a, b, weight in training]
    links = tuple(map(np.concatenate, zip(*data)))
    before = np.array([poses[i] for i in ids])
    empty_int = np.empty(0, int)
    empty = np.empty(0)
    lines = (empty_int, np.empty((0, 3)), empty_int, empty_int, empty, empty)
    proposed, _, _ = bundle_passes(before, before, links, lines, (empty_int, empty_int, empty),
                                    np.diag(K)[:2], planar_projection, plane_basis,
                                    active_poses=np.array([i in active for i in ids]), pose_prior=(3., 11., 11.))
    candidate = {**poses, **dict(zip(ids, proposed))}
    fitted = {i: plane_h(pose)@invK for i, pose in candidate.items()}

    def errors(records, transforms, ceiling=None):
        residuals = []
        for i, j, _, _, a, b in records:
            warp = np.linalg.solve(transforms[j], transforms[i])
            error = np.linalg.norm(points_h(warp, a)-b, axis=1)
            if ceiling is not None:
                original = np.linalg.solve(Hs[j], Hs[i])
                error = error[np.linalg.norm(points_h(original, a)-b, axis=1) <= ceiling]
            residuals.extend(error)
        return np.percentile(residuals, [50, 90]) if residuals else np.zeros(2)

    held = [link for link in long_links if link[1] in withheld_frames]
    long_before, long_after = (errors(held, h) for h in (Hs, fitted))
    near_before, near_after = (errors(neighbours, h, ceiling=5.) for h in (Hs, fitted))
    long_ratio = [.92, .98] if traversed_only else [.88, 1.]
    local_tolerance = [.14, .30] if traversed_only else [.22, .40]
    accepted = (np.all(long_after <= np.asarray(long_ratio)*long_before)
                and long_after[0] < long_before[0] and np.all(near_after <= near_before+local_tolerance))
    report = dict(applied=bool(accepted), long_baseline_pairs=len(long_links), held_out_views=len(withheld_frames),
                  long_holdout_median_p90_px=[long_before.tolist(), long_after.tolist()],
                  temporal_holdout_median_p90_px=[near_before.tolist(), near_after.tolist()],
                  fixed_cross_pass_anchors=len(revisit_anchors & set(window)))
    return (candidate if accepted else poses), report


def fit_turn_view(gray, bounds, frames, Hs, poses, seeds, valid, K, fraction):
    """Localize a render-only frame against the two already registered views around it."""
    left, right = bounds
    start = poses[left]+fraction*(poses[right]-poses[left])
    start[2] = poses[left][2]+fraction*np.angle(np.exp(1j*(poses[right][2]-poses[left][2])))
    training, held = [], []
    for j in bounds:
        if len(seeds[j]) < 20:
            return None
        tracks = step_tracks(frames[j].gray, gray, [(j, seeds[j], seeds[j])], valid)
        result = verify_matches(*tracks[0][1:], strict=True) if tracks else None
        if result is None:
            return None
        a, b, ha, hb, _ = result
        training.append((points_h(Hs[j], a), b))
        held.append((points_h(Hs[j], ha), hb))
    points, pixels = (np.concatenate(parts) for parts in zip(*training))
    focal = np.diag(K)[:2]
    centre = K[:2, 2]

    def project(pose, ground):
        rays = ground_to_ray(np.broadcast_to(pose, (len(ground), 6)), ground, plane_basis)
        return rays*focal+centre

    limit = np.array([.13, .13, .09, .12, .10, .10])
    fit = least_squares(lambda pose: (project(pose, points)-pixels).ravel(), start,
                        bounds=(start-limit, start+limit), loss='soft_l1', f_scale=1.4, max_nfev=24)
    errors = [np.linalg.norm(project(fit.x, ground)-observed, axis=1) for ground, observed in held]
    if any(np.median(e) > 2.5 or np.mean(e < 3) < .65 for e in errors):
        return None
    return fit.x, float(np.median(np.concatenate(errors)))


def add_turn_views(folder, frames, Hs, poses, K, maps, valid, times, turns):
    """Recover coverage between turn keyframes without moving any registered keyframe."""
    anchors = sorted(poses)
    keyframe_numbers = {frame.number for frame in frames}
    t = (times-times[0])*1e-9
    scheduled = {}
    for a, b in zip(anchors, anchors[1:]):
        before, after = frames[a], frames[b]
        if after.t-before.t > .32:
            continue
        for n in range(before.number+1, after.number, 2):
            if n not in keyframe_numbers and in_turn(t[n], turns):
                scheduled[n] = (a, b)
    if not scheduled:
        return frames, Hs, poses, {}
    frames, Hs, poses = list(frames), dict(Hs), dict(poses)
    height, width = valid.shape
    y, x = np.ogrid[:height, :width]
    seeds = {j: feature_seeds(frames[j].gray, ground_mask(valid, (x, y), Hs[j][2], .45))
             for j in sorted({i for adjacent in scheduled.values() for i in adjacent})}
    _, _, exposure_ns, _ = frame_logs(folder)
    invK = np.linalg.inv(K)
    cap = cv.VideoCapture(str(folder/'movie.mp4'))
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    accepted = []
    try:
        for n in range(max(scheduled)+1):
            if not cap.grab():
                raise ValueError(f'Decode failure at {n}')
            if n not in scheduled:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError(f'Decode failure at {n}')
            gray = cv.cvtColor(cv.resize(bgr, (width, height), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
            gray = cv.remap(gray, *maps, cv.INTER_LINEAR)
            a, b = scheduled[n]
            before, after = frames[a], frames[b]
            fraction = (t[n]-before.t)/(after.t-before.t)
            fit = fit_turn_view(gray, (a, b), frames, Hs, poses, seeds, valid, K, fraction)
            if fit is None:
                continue
            pose, error = fit
            i = len(frames)
            H = plane_h(pose)@invK
            if not np.any(ground_mask(valid, (x, y), H[2], .34)):
                continue
            exposure = float(exposure_ns[n]*1e-6) if exposure_ns[n] > 0 else None
            # Prefer an anchor if either neighbour indicates blur while turning.
            blur = max((f.rotational_blur_px for f in (before, after) if f.rotational_blur_px is not None), default=None)
            frames.append(Frame(n, float(t[n]), gray, np.empty((0, 2)), None, pose[4:6], exposure, blur))
            Hs[i], poses[i] = H, pose
            accepted.append(dict(frame=n, reference_frames=[before.number, after.number],
                                 median_held_out_working_px=round(error, 3)))
    finally:
        cap.release()
    return frames, Hs, poses, dict(attempted=len(scheduled), accepted=accepted)


def trusted_support(i, frames, Hs, ids, allowed, neighbour_masks, project_width):
    """Require a second view consistent with a ground-plane warp around each pixel."""
    f = frames[i]
    close = sorted((j for j in ids if j!=i and abs(frames[j].t-f.t)<1.5),
                   key=lambda j: abs(frames[j].t-f.t))
    other = []
    for direction in [-1,1]:
        side = [j for j in close if (j-i)*direction>0]
        for dt in [.20,.48,.80]:
            if side:
                j=min(side,key=lambda j:abs(abs(frames[j].t-f.t)-dt))
                if j not in other:
                    other.append(j)
    h = allowed.shape[0]
    bottom = project_width
    current = f.gray[:,:bottom]
    supported=np.zeros_like(current)
    cy = cv.GaussianBlur(current,(5,5),0).astype(np.float32)
    for j in other:
        warp = np.linalg.solve(Hs[i],Hs[j])
        ref = cv.warpPerspective(frames[j].gray,warp,(bottom,h))
        mask = cv.warpPerspective(neighbour_masks[j],warp,(bottom,h),flags=cv.INTER_NEAREST)
        ref = cv.GaussianBlur(ref,(5,5),0).astype(np.float32)
        diff = cy-ref
        # A mild, spatially slow brightness difference between exposures is allowed.
        offset = cv.GaussianBlur(diff,(0,0),10).clip(-16,16)
        mad = cv.boxFilter(np.abs(diff-offset),-1,(11,11))
        agreement = ((mad<10)&(mask!=0)).astype(np.uint8)
        supported += agreement
    mask=np.zeros_like(allowed)
    confirmed = supported > 0
    mask[:,:bottom] = confirmed*np.uint8(255)
    mask=cv.bitwise_and(mask,allowed)
    return cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((5,5),np.uint8))


def encode(path,img):
    ok,data=cv.imencode('.png',img,[cv.IMWRITE_PNG_COMPRESSION,4])
    if not ok:
        raise OSError(f'Cannot encode {path}')
    path.write_bytes(data.tobytes())


def apply_reviewed_road_mask(canvas, source, ground_to_pixels, review):
    """Clip scene-specific boundaries and occlusions in the reconstructed plane."""
    outline = review.get('include_ground_polygon')
    mask = np.full(source.shape, int(outline is None), dtype=np.uint8)
    if outline is not None:
        include = np.rint(points_h(ground_to_pixels, outline)).astype(np.int32)
        cv.fillPoly(mask, [include], 1)
    for polygon in review.get('occluded_ground_polygons', []):
        occlusion = np.rint(points_h(ground_to_pixels, polygon)).astype(np.int32)
        cv.fillPoly(mask, [occlusion], 0)
    clipped = (mask == 0) & (source != 0)
    canvas[clipped] = 0
    source[clipped] = 0
    return int(np.count_nonzero(clipped))


def apply_curb_mask(canvas, source, to_png, curb_params):
    """Keep the two pavement strips and their junction, bounded by the far curb."""
    width = source.shape[1]
    height = source.shape[0]
    pixel_to_ground = np.linalg.inv(to_png)
    angles = np.asarray(curb_params)[:, 0]
    across_axes = np.column_stack((np.cos(angles), np.sin(angles)))@pixel_to_ground[:2]
    x = np.arange(width, dtype=np.float32)[None, :]
    # A small inset keeps interpolated pixels on the roadway side of the curb.
    inset = .06
    removed = 0
    for begin in range(0, height, 256):
        end = min(begin+256, height)
        y = np.arange(begin, end, dtype=np.float32)[:, None]
        across = [a*x+b*y+offset for a, b, offset in across_axes]
        _, first_left, first_right = curb_params[0]
        _, next_left, next_right = curb_params[1]
        approach = (across[0] >= first_left+inset) & (across[0] <= first_right-inset)
        departure = across[1] >= next_left+inset
        inside = (approach | departure) & (across[1] <= next_right-inset)
        clipped = (~inside) & (source[begin:end] != 0)
        canvas[begin:end][clipped] = 0
        source[begin:end][clipped] = 0
        removed += int(clipped.sum())
    return removed


def output_geometry(bounds, rotation, bounded=True):
    """Cover the rotated ground footprint with one scale along both axes."""
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    extent = high-low
    scale = PIXELS_PER_HEIGHT
    if not np.isfinite(extent).all() or np.any(extent <= 0):
        raise ValueError('Invalid ground footprint for the panorama.')
    if bounded and (np.prod(extent*scale+6) > MAX_OVERVIEW_PIXELS or max(extent*scale+6) > MAX_OVERVIEW_SIDE):
        scale = min((MAX_OVERVIEW_SIDE-6)/max(extent), np.sqrt(.98*MAX_OVERVIEW_PIXELS/np.prod(extent)))
    lo = np.floor(low*scale)-2
    wh = np.ceil(high*scale-lo+3).astype(int)
    transform = np.eye(3)
    transform[:2, :2] = scale*rotation
    transform[:2, 2] = -lo
    return transform, wh, scale


def estimated_image_blur(i, frames, Hs, nearby, allowed):
    frame = frames[i]
    if frame.exposure_ms is None:
        return frame.rotational_blur_px
    height, width = allowed.shape
    px, py = np.meshgrid(np.linspace(0, width-1, 9).astype(int), np.linspace(0, height-1, 9).astype(int))
    keep = allowed[py, px] != 0
    points = np.column_stack((px[keep], py[keep]))
    neighbours = [j for j in nearby if .045 <= abs(frames[j].t-frame.t) <= .30]
    speed = []
    for side in (-1, 1):
        choices = [j for j in neighbours if (frames[j].t-frame.t)*side > 0]
        if not choices:
            continue
        j = min(choices, key=lambda q: abs(frames[q].t-frame.t))
        expected = points_h(np.linalg.solve(Hs[j], Hs[i]), points)
        inside = ((expected >= 0) & (expected < [width, height])).all(axis=1)
        if np.count_nonzero(inside) >= 5:
            velocity = np.linalg.norm(expected[inside]-points[inside], axis=1)/abs(frames[j].t-frame.t)
            speed.append(np.median(velocity))
    values = [value for value in [frame.rotational_blur_px, np.median(speed)*frame.exposure_ms*1e-3 if speed else None]
              if value is not None]
    return float(max(values)) if values else None


def rasterize_view(pyramid, raw_map, H, contour, wh, support, regular, quality, fallback_score):
    region = points_h(H, contour)
    left, top = np.maximum(np.floor(region.min(axis=0))-2, 0).astype(int)
    right, bottom = np.minimum(np.ceil(region.max(axis=0))+3, wh).astype(int)
    local = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]])@H
    size = (int(right-left), int(bottom-top))
    colour, confirmed, density = native_samples(pyramid, raw_map, support, local, size)
    score = cv.warpPerspective(quality, local, size)*density
    if fallback_score is not None:
        weight = cv.warpPerspective((regular != 0).astype(np.float32), local, size)
        fallback = confirmed & (weight < 1.)
        score[fallback] = fallback_score*density[fallback]
    return (int(left), int(top)), colour, score, confirmed


def render(folder,output,frames,Hs,poses,edges,K,resize,maps,valid,metadata,times,fit,calib,joint,review,orientation='auto'):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix='.render-tiles-') as td:
        return render_session(folder,output,frames,Hs,poses,edges,K,resize,maps,valid,metadata,times,fit,calib,joint,
                              review,Path(td),orientation)


def render_session(folder,output,frames,Hs,poses,edges,K,resize,maps,valid,metadata,times,fit,calib,joint,review,scratch,
                   orientation='auto'):
    keyframe_count = len(frames)
    h,w=valid.shape
    curbs = fit.get('curbs')
    roi = CURB_ROI if curbs is not None else ROI
    automatic = review is None
    events = motion_events(frames, poses, edges)
    turn_sampling = {}
    if automatic and events['turns']:
        frames, Hs, poses, turn_sampling = add_turn_views(folder, frames, Hs, poses, K, maps, valid, times,
                                                         events['turns'])
    ids=sorted(Hs, key=lambda i: frames[i].number)
    turn_views = {i for i in ids if automatic and in_turn(frames[i].t, events['turns'])}
    if automatic:
        y, x = np.ogrid[:h, :w]
        @lru_cache(maxsize=48)
        def allowed_at(i):
            return ground_mask(valid, (x, y), Hs[i][2], .34)

        contours = {}
        for i in ids:
            points = mask_hull(allowed_at(i))
            if points is not None:
                contours[i] = points
        ids = list(contours)
        if not ids:
            raise ValueError('No calibrated camera views point sufficiently toward the ground.')
    else:
        poly = roi*np.array([w-1,h-1])
        if curbs is not None and any(np.any(np.c_[poly, np.ones(len(poly))] @ Hs[i][2] < .12) for i in ids):
            raise ValueError('The source road region goes too near the projection horizon.')
        contours = dict.fromkeys(ids, poly)
        allowed_masks = dict.fromkeys(ids, feature_mask(valid.shape, roi)&valid)
        neighbour_masks = dict.fromkeys(ids, valid if curbs is not None else feature_mask(valid.shape, FEATURE_ROI))
        project_width = min(w, int(np.ceil(w*roi[:, 0].max()))+2)
    keyframe_ids = [i for i in ids if i < keyframe_count]
    view_times = [frames[i].t for i in ids]
    boundary=np.vstack([points_h(Hs[i],contours[i]) for i in ids])
    positions = np.asarray([poses[i][:2] for i in keyframe_ids])
    rotation, orientation_report = output_orientation(
        positions, [frames[i].t for i in keyframe_ids], boundary, orientation,
        curb_parameters=curbs['parameters'] if curbs is not None else None)
    boundary = boundary@rotation.T
    to_png, wh, scale = output_geometry(boundary, rotation)
    canvas=np.zeros((wh[1],wh[0],4),np.uint8)
    best=np.zeros(canvas.shape[:2],np.float32)
    owner_dtype = np.uint16 if len(times)<=65535 else np.uint32
    source=np.zeros(canvas.shape[:2],owner_dtype)
    raw_map = cv.initUndistortRectifyMap(np.asarray(calib['K']), np.asarray(calib['dist']), None, K,
                                         (w,h), cv.CV_32FC1)
    detail = None
    if scale < PIXELS_PER_HEIGHT:
        native_plane, detail_size, _ = output_geometry(boundary, rotation, bounded=False)
        detail = DetailTiles(scratch, detail_size, native_plane, owner_dtype)
    frame_by_number={frames[i].number:i for i in ids}
    ground_positions = {i: poses[i][:2] for i in ids} if automatic else None
    cap=cv.VideoCapture(str(folder/'movie.mp4'))
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    info=[]
    alignment = fit.get('automatic_curb_refinement', {}).get('boundary_alignment', {})
    lines = alignment.get('contact_lines', []) if alignment.get('applied') else []
    def render_view(n, bgr):
        i=frame_by_number[n]; f=frames[i]
        nearby = ids[bisect_left(view_times, f.t-1.5):bisect_right(view_times, f.t+1.5)]
        if automatic:
            local_masks = {j: allowed_at(j) for j in nearby}
            allowed = local_masks[i]
            supported, confidence, evidence = supported_ground(
                i, frames, Hs, [j for j in nearby if j < keyframe_count], local_masks, ground_positions,
                turning=i in turn_views, supplemental=i >= keyframe_count,
                turn_references=[j for j in nearby if j >= keyframe_count])
        else:
            allowed = allowed_masks[i]
            supported = trusted_support(i, frames, Hs, nearby, allowed, neighbour_masks, project_width)
            confidence, evidence = 1., None
        H=to_png@Hs[i]
        pyramid = image_pyramid(bgr)
        # Pixel ownership goes to one observation only. A broad distance taper
        # and frame-level focus score prefer central, sharp, supported imagery.
        regular = supported
        if i in turn_views:
            regular = np.where(confidence > TURN_SUPPORT_CONFIDENCE, supported, np.uint8(0))
        distance=cv.distanceTransform(regular,cv.DIST_L2,3)
        score_scale=np.clip(cv.Laplacian(f.gray,cv.CV_32F)[allowed!=0].var()**.25/3,.55,1.6)
        motion_blur = estimated_image_blur(i, frames, Hs, nearby, allowed)
        if motion_blur is not None:
            score_scale *= np.clip(1/(1+(motion_blur/4)**2), .4, 1)
        quality=np.sqrt(distance)*score_scale*confidence*native_focus_weight(bgr, raw_map, allowed)
        fallback = .03*score_scale if i in turn_views else None
        main = rasterize_view(pyramid, raw_map, H, contours[i], wh, supported, regular, quality, fallback)
        curb_preference(main[2], main[0], to_png, poses[i], lines)
        tile = None
        if detail is not None:
            tile = rasterize_view(pyramid, raw_map, detail.transform@Hs[i], contours[i],
                                  (detail.width, detail.height), supported, regular, quality, fallback)
            curb_preference(tile[2], tile[0], detail.transform, poses[i], lines)
        record = dict(frame=n,timestamp_ns=int(times[n]),
                         H_undistorted_original_px_to_png=(H@resize).tolist(),
                         pose_xy_yaw_logheight_pitch_roll=poses[i].tolist(),
                         exposure_ms=f.exposure_ms, estimated_rotational_blur_working_px=f.rotational_blur_px,
                         estimated_capture_blur_working_px=motion_blur,
                         support_fraction_of_roi=round(float(np.count_nonzero(supported)/np.count_nonzero(allowed)),4),
                         **({'coverage_evidence': evidence} if evidence is not None else {}))
        return main, tile, record

    def compose(result):
        ((left, top), colour, score, confirmed), tile, record = result
        n = record['frame']
        area = np.s_[top:top+confirmed.shape[0], left:left+confirmed.shape[1]]
        select_samples(canvas[area], best[area], source[area], colour, score, confirmed, n)
        if tile is not None:
            (left, top), colour, score, confirmed = tile
            detail.compose(left, top, colour, score, confirmed, n)
        info.append(record)

    # Render independent observations concurrently. Resolve ownership strictly
    # in recording order, with a bounded number of full-resolution rasters.
    workers = worker_count() if detail is None else min(2, worker_count())
    pending = deque()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n in range(len(times)):
                if not cap.grab():
                    raise ValueError(f'Decode failure at {n}')
                if n not in frame_by_number:
                    continue
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(f'Decode failure at {n}')
                pending.append(pool.submit(render_view, n, bgr))
                if len(pending) >= workers:
                    compose(pending.popleft().result())
            while pending:
                compose(pending.popleft().result())
    finally:
        cap.release()
    reviewed_mask = None
    if curbs is not None:
        removed = apply_curb_mask(canvas, source, to_png, curbs['parameters'])
        reviewed_mask = dict(first_timestamp_ns=int(times[0]), method='Observed curb pairs and longitudinal pavement joint in ground coordinates',
                             excluded_pixels=removed)
        if review.get('occluded_ground_polygons'):
            occluded = apply_reviewed_road_mask(canvas, source, to_png, review)
            reviewed_mask.update(occluded_ground_polygons=review['occluded_ground_polygons'],
                                 excluded_pixels=removed+occluded, occluded_pixels=occluded)
    elif review is not None and 'include_ground_polygon' in review:
        removed = apply_reviewed_road_mask(canvas, source, to_png, review)
        reviewed_mask = {**review, 'excluded_pixels': removed}
    assert np.array_equal(source!=0,canvas[:,:,3]!=0)
    if not np.any(source):
        raise ValueError('No validated ground coverage.')
    unmatched = [fr.number for i,fr in enumerate(frames[:keyframe_count]) if i not in contours]
    report=dict(session=folder.name,accelerator=accelerator.status(),projection='Orthographic projection onto a locally planar ground surface; no absolute ground scale or heading.',
                image_size_px=wh.tolist(),input_image_size_px=calib['image_size'],working_image_size_px=[w,h],
                scale={'pixels_per_first_camera_height':float(scale),'metres_per_pixel':None},
                orientation=orientation_report,
                H_ground_units_to_png=to_png.tolist(),
                camera=dict(K_original=calib['K'],dist=calib['dist'],rotation_imu_to_camera=joint['rotation_imu_to_camera'],
                            time_offset_camera_minus_imu_s=joint['time_offset_camera_minus_imu_s'],
                            gravity_direction_validated=joint['gravity_direction_validated'],imu_translation_used=False),
                encoded_orientation='unrotated x right, y down. Undistort original pixels with K,D,P=K before applying H.',
                plane_axes=('Ground -y points to the initial heading; no north datum. '
                            'H_ground_units_to_png maps ground coordinates to the oriented image (x right, y down).'),
                road_mask_polygon_fraction=None if automatic else roi.tolist(),
                road_mask_method='View-dependent ground-ray depth and multiview agreement' if automatic else 'Reviewed ground region',
                reviewed_ground_mask=reviewed_mask,
                source_pixel_rule=('Ground mask, valid lens remap, and agreed source interpolation footprint. '
                                   'A single frame supplies each covered pixel. Zero means uncovered.'),
                source_frame_encoding=('uint16 frame index plus one' if owner_dtype == np.uint16 else
                                       'Three uint16 OpenCV channels, low word in B, high word in G, R zero. '
                                       'The reconstructed value is the frame index plus one.'),
                rendering=dict(method='Single combined inverse ground projection and lens remap from original video pixels',
                               prefilter='Area filtering when both axes minify, bounded cubic inside verified native support, '
                                         'bilinear at support edges',
                               owner_score='Native local detail relative to coarse contrast, sampling density, capture blur, '
                                           'ground agreement and support distance',
                               preferred_pixels_per_first_camera_height=PIXELS_PER_HEIGHT),
                limits='Locally planar, approximately level road. Reflective puddles, blur, occlusions, height changes and similar textures can reduce accuracy. Output covers only validated near-field imagery. Revisit search is spatially bounded.',
                input_frames=len(times),keyframes_sampled=keyframe_count,keyframes_registered=len(keyframe_ids),
                unmatched_keyframes=unmatched,
                registration_status='partial' if unmatched else 'complete',
                registered_frame_range=[frames[ids[0]].number, frames[ids[-1]].number],
                unsupported_keyframes=[item['frame'] for item in info if item['support_fraction_of_roi']==0
                                       and frame_by_number[item['frame']] < keyframe_count],
                motion_events=events,
                covered_pixels=int(np.count_nonzero(source)),canvas_pixels=int(source.size),camera_metadata=metadata,
                optimizer=fit,validation=dict(method='Every fifth correspondence withheld before per-edge RANSAC and global fitting. Residuals in working image pixels include putative match outliers.',
                optical_flow_edges=sum(e['method']=='frame-by-frame optical flow' for e in edges),
                edge_count=len(edges),median_edge_holdout_px=float(np.median([e['held_out_median_px'] for e in edges])),
                p90_edge_holdout_px=float(np.percentile([e['held_out_median_px'] for e in edges],90)),
                all_holdout_matches=sum(e['held_out_count'] for e in edges),within_3px=sum(e['held_out_within_3px'] for e in edges)),
                frames=info,edges=edges)
    if turn_sampling:
        report['turn_sampling'] = turn_sampling
    def clip_detail(image, owners, local_plane):
        if curbs is not None:
            apply_curb_mask(image, owners, local_plane, curbs['parameters'])
            if review.get('occluded_ground_polygons'):
                apply_reviewed_road_mask(image, owners, local_plane, review)
        elif review is not None and 'include_ground_polygon' in review:
            apply_reviewed_road_mask(image, owners, local_plane, review)

    write_products(output, canvas, source, report, detail, clip_detail)
    print(f'{folder.name}: {wh.tolist()} pixels, {report["covered_pixels"]} covered; residual {report["validation"]["median_edge_holdout_px"]:.2f} px',flush=True)
    if unmatched:
        print(f'{folder.name}: partial panorama. {len(unmatched)} unregistered keyframes '
              f'(first {unmatched[0]}, last {unmatched[-1]}). See metadata.json.', flush=True)
    return not unmatched


def write_products(output, canvas, source, report, detail=None, clip=None):
    output.mkdir(parents=True,exist_ok=True)
    # Stage this session together. Publish JSON last so checksums identify its images.
    with tempfile.TemporaryDirectory(dir=output,prefix='.render-') as td:
        stage=Path(td)
        products={'panorama.png':canvas,'coverage.png':canvas[:,:,3],'source_frame.png':encode_source(source)}
        for name,img in products.items():
            encode(stage/name,img)
        names = list(products)
        if detail is not None:
            names.append('detail_tiles.zip')
            report['detail_atlas'] = detail.write(stage/names[-1], clip)
        report['sha256']={name:file_sha256(stage/name) for name in names}
        (stage/'metadata.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        for name in [*names,'metadata.json']:
            os.replace(stage/name,output/name)


def read_curb_colors(folder, frames, indices, maps, size):
    cap = cv.VideoCapture(str(folder/'movie.mp4'))
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    next_frame = 0
    try:
        for i in indices:
            target = frames[i].number
            if target-next_frame > 90:
                cap.set(cv.CAP_PROP_POS_FRAMES, target)
                next_frame = int(cap.get(cv.CAP_PROP_POS_FRAMES))
            while next_frame <= target:
                if not cap.grab():
                    return
                next_frame += 1
            ok, image = cap.retrieve()
            if not ok:
                return
            working = cv.resize(image, size, interpolation=cv.INTER_AREA)
            working = cv.remap(working, *maps, cv.INTER_LINEAR)
            yield i, cv.cvtColor(working, cv.COLOR_BGR2Lab)[:, :, 1:].copy()
    finally:
        cap.release()


def convert(folder,out,calib,joint,review,orientation='auto'):
    cv.setRNGSeed(2026)
    prepared = prepare(folder,calib,joint,review)
    frames,K,resize,maps,valid,metadata,times,temporal_tracks=prepared
    if review is not None and review['first_timestamp_ns'] != int(times[0]):
        review = None
    graph = initialize_temporal_graph(frames, K, temporal_tracks)
    if temporal_tracks is not None and len(graph[1]) < len(frames):
        # Recover a broken chain using genuine intermediate observations before global fitting.
        attempts = []
        for spacing in (7, 3, 2):
            if spacing == 7:
                candidate, candidate_graph = prepared, graph
            else:
                cv.setRNGSeed(2026)
                candidate = prepare(folder,calib,joint,maximum_spacing=spacing)
                candidate_graph = initialize_temporal_graph(candidate[0], candidate[1], candidate[-1])
            sampled = candidate[0]
            connected = candidate_graph[1]
            attempts.append(dict(maximum_spacing_frames=spacing, sampled=len(sampled), connected=len(connected),
                                 last_connected_frame=sampled[max(connected)].number))
            print(f'{folder.name}: spacing {spacing}, {len(connected)}/{len(sampled)} connected, '
                  f'last raw frame {sampled[max(connected)].number}', flush=True)
            score = (sampled[max(connected)].number, len(connected)/len(sampled))
            best = (prepared[0][max(graph[1])].number, len(graph[1])/len(prepared[0]))
            if score > best:
                prepared, graph = candidate, candidate_graph
            if len(connected) == len(sampled):
                break
        frames,K,resize,maps,valid,metadata,times,temporal_tracks=prepared
        metadata['temporal_sampling_attempts'] = attempts
    print(f'{folder.name}: {len(frames)} sampled frames',flush=True)
    # Several independent geometry checks read the same chroma planes.
    # Cache only within this recording and release before allocating the canvas.
    colors = {}
    capacity = (384 << 20) // (2 * valid.size)
    def source_colors(indices):
        indices = list(indices)
        missing = [i for i in indices if i not in colors]
        stream = read_curb_colors(folder, frames, missing, maps, valid.shape[::-1])
        for i in indices:
            if i in colors:
                yield i, colors[i]
            else:
                item = next(stream, None)
                if item is None:
                    return
                if len(colors) < capacity:
                    colors[i] = item[1]
                yield item

    Hs,poses,edges,fit=solve_graph(frames,K,review,temporal_tracks,valid,graph,source_colors)
    colors.clear()
    return render(folder,out/folder.name,frames,Hs,poses,edges,K,resize,maps,valid,metadata,times,fit,calib,joint,review,
                  orientation)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'toBeConverted')
    p.add_argument('--output',type=Path,default=ROOT/'converted')
    p.add_argument('--session',help='Convert a single recording directory name.')
    p.add_argument('--orientation', choices=('auto', 'horizontal', 'vertical'), default='auto',
                   help='Align the main road direction to the nearest image axis, or choose an axis explicitly.')
    p.add_argument('--intrinsics',type=Path,default=ROOT/'camera-calibration'/'intrinsics.json')
    p.add_argument('--joint',type=Path,default=ROOT/'uni-calibration'/'joint.json')
    p.add_argument('--road-masks',type=Path,help='JSON with optional reviewed ground outlines and occlusions by session.')
    p.add_argument('--device', choices=('auto', 'cpu'), default='auto',
                   help='Use compatible CUDA acceleration when available, or force CPU only.')
    args=p.parse_args()
    accelerator.configure(args.device)
    cv.setNumThreads(min(6, os.cpu_count() or 2))
    calib=load_json(args.intrinsics); joint=load_json(args.joint)
    if joint.get('input_sha256',{}).get('intrinsics.json')!=hashlib.sha256(args.intrinsics.read_bytes()).hexdigest():
        p.error('Camera/IMU solution references a different intrinsics file.')
    if not all(joint.get(key) for key in ('gravity_direction_validated','time_offset_validated','rotation_validated')):
        p.error('Camera/IMU rotation, gravity and time alignment must pass validation.')
    default_masks = ROOT/'road_masks.json'
    road_masks = load_json(args.road_masks) if args.road_masks else (load_json(default_masks) if default_masks.is_file() else {})
    paths=[args.input/args.session] if args.session else sorted(d for d in args.input.iterdir() if d.is_dir() and re.fullmatch(r'\d{4}(?:_\d\d){5}',d.name))
    if not paths:
        p.error('No date-named recordings found.')
    complete = [convert(folder,args.output,calib,joint,road_masks.get(folder.name),args.orientation) for folder in paths]
    return 0 if all(complete) else 2
