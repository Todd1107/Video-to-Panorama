"""Discover long, repeatedly observed roadside lines in calibrated source frames."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class Observation:
    frame: int
    pixels: np.ndarray
    points: np.ndarray
    direction: np.ndarray
    score: float


def project(matrix, pixels):
    homogeneous = np.column_stack((pixels, np.ones(len(pixels)))) @ matrix.T
    return homogeneous[:, :2]/homogeneous[:, 2, None]


def direction_distance(first, second):
    """Angle between undirected axes, in radians."""
    return np.arccos(np.clip(abs(first @ second), 0, 1))


def weighted_axis(vectors, weights):
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    x = np.dot(weights, np.cos(2*angles))
    y = np.dot(weights, np.sin(2*angles))
    angle = .5*np.arctan2(y, x)
    return np.array([np.cos(angle), np.sin(angle)])


def source_lines(gray, matrix, pose, detector):
    raw, _, _, _ = detector.detect(gray)
    if raw is None:
        return []
    pixels = raw.reshape(-1, 2, 2)
    heading = np.array([np.sin(pose[2]), -np.cos(pose[2])])
    height = np.exp(pose[3])
    depth = pixels @ matrix[2, :2]+matrix[2, 2]
    along_h = heading @ matrix[:2]-(heading @ pose[:2])*matrix[2]
    along = pixels @ along_h[:2]+along_h[2]
    # Clip long detections at the near-ground limit instead of discarding the close portion.
    lower = np.zeros(len(pixels))
    upper = np.ones(len(pixels))
    for pair in (depth-.32, along-.1*height*depth, 3.05*height*depth-along):
        a, b = pair.T
        crossing = np.divide(a, a-b, out=np.zeros_like(a), where=a != b)
        lower = np.where(a < 0, np.maximum(lower, crossing), lower)
        upper = np.where(b < 0, np.minimum(upper, crossing), upper)
        upper[(a < 0) & (b < 0)] = -1
    valid = (upper > lower) & (np.linalg.norm(pixels[:, 1]-pixels[:, 0], axis=1)*(upper-lower) >= 32)
    limits = np.stack((lower[valid], upper[valid]), axis=1)
    pixels = pixels[valid, :1]+limits[:, :, None]*np.diff(pixels[valid], axis=1)
    if not len(pixels):
        return []
    ground = project(matrix, pixels.reshape(-1, 2)).reshape(-1, 2, 2)
    vectors = ground[:, 1]-ground[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    axes = vectors/np.maximum(lengths[:, None], 1e-9)
    right = np.array([-heading[1], heading[0]])
    centres = ground.mean(axis=1)-pose[:2]
    across = centres @ right / height
    along = centres @ heading / height
    valid = ((np.abs(axes @ heading) > np.cos(np.deg2rad(19))) &
             (np.abs(across) >= .38) & (np.abs(across) <= 2.45) &
             (along >= .10) & (along <= 3.05) & (lengths >= .20))
    candidates = []
    h, w = gray.shape[:2]
    for i in np.flatnonzero(valid):
        px = pixels[i]
        segment = px[1]-px[0]
        normal = np.array([-segment[1], segment[0]])/np.linalg.norm(segment)
        midpoints = px[0]+np.linspace(.12, .88, 12)[:, None]*segment
        near_a = np.rint(midpoints+4*normal).astype(int)
        near_b = np.rint(midpoints-4*normal).astype(int)
        sampleable = ((near_a[:, 0] >= 0) & (near_a[:, 0] < w) & (near_a[:, 1] >= 0) &
                      (near_a[:, 1] < h) & (near_b[:, 0] >= 0) & (near_b[:, 0] < w) &
                      (near_b[:, 1] >= 0) & (near_b[:, 1] < h))
        if sampleable.sum() < 10:
            continue
        a = gray[near_a[sampleable, 1], near_a[sampleable, 0]].astype(float)
        b = gray[near_b[sampleable, 1], near_b[sampleable, 0]].astype(float)
        if min(np.percentile(a, 10), np.percentile(b, 10)) < 8:
            continue
        contrast = abs(np.median(a-b))
        if contrast < 7:
            continue
        score = np.sqrt(min(lengths[i], 1.1))*np.sqrt(min(contrast/14, 3))
        # Remove tempting tiny offsets from raised curb tops by preferring a near-depth observation.
        score *= 1/(1 + .08*along[i]**2)
        candidates.append((px, ground[i], axes[i], float(score), int(np.sign(across[i]))))
    candidates.sort(key=lambda row: -row[3])
    return candidates[:22]


def walking_sections(frames, poses, *, min_duration=5., min_samples=13):
    indices = np.array(sorted(poses))
    times = np.array([frames[i].t for i in indices])
    pos = np.array([poses[i] for i in indices])
    if len(times) < 20 or times[-1]-times[0] < 8:
        return []
    headings = np.unwrap(pos[:, 2])
    imu = [(frame.t, frame.imu_heading) for frame in frames if frame.imu_heading is not None]
    if imu:
        imu_t, imu_yaw = np.asarray(imu).T
        headings = np.interp(times, imu_t, imu_yaw)
    before = np.maximum(times-.55, times[0])
    after = np.minimum(times+.55, times[-1])
    fast_turn = abs(np.interp(after, times, headings)-np.interp(before, times, headings)) > .18
    displacement = (np.column_stack([np.interp(after, times, p) for p in pos[:, :2].T])
                    -np.column_stack([np.interp(before, times, p) for p in pos[:, :2].T]))
    usable = ~fast_turn & (np.linalg.norm(displacement, axis=1) >= .20)
    # Leave a margin around turns so nearby tangent evidence cannot straighten through them.
    bad = times[fast_turn]
    if len(bad):
        indices_right = np.searchsorted(bad, times)
        near_left = bad[np.clip(indices_right-1, 0, len(bad)-1)]
        near_right = bad[np.clip(indices_right, 0, len(bad)-1)]
        usable &= np.minimum(abs(times-near_left), abs(times-near_right)) >= .80
    positions = np.flatnonzero(usable)
    if not len(positions):
        return []
    portions = np.split(positions, np.flatnonzero(np.diff(times[positions]) > 1.)+1)
    sections = []
    for run in portions:
        begin = 0
        while begin < len(run):
            baseline = headings[run[begin]]
            end = begin+1
            while end < len(run) and abs(headings[run[end]]-baseline) <= np.deg2rad(24):
                end += 1
            window = run[begin:end]
            begin = end
            if len(window) < min_samples+3 or times[window[-1]]-times[window[0]] < min_duration:
                continue
            chosen = []
            for j in window:
                if not chosen or times[j]-times[chosen[-1]] >= .35:
                    chosen.append(j)
            if len(chosen) >= min_samples:
                sections.append((indices[chosen], headings[chosen]))
    return sections


def fit_side(candidates, frame_numbers, headings, poses):
    if len(candidates) < 14:
        return None
    frames = np.array([x.frame for x in candidates])
    centres = np.array([x.points.mean(axis=0) for x in candidates])
    directions = np.array([x.direction for x in candidates])
    scores = np.array([x.score for x in candidates])
    frame_rows = np.searchsorted(frame_numbers, frames)
    course = np.array([poses[i][:2] for i in frame_numbers])
    course_axis = course[-1]-course[0]
    travel = np.linalg.norm(course_axis)
    if travel < 3.2:
        return None
    course_axis /= travel
    best = None
    # A line hypothesis must recur at different stations, not merely across neighboring images.
    anchors = candidates[::max(1, len(candidates)//100)]
    angles = np.linspace(-11, 11, 17)*np.pi/180+np.arctan2(course_axis[1], course_axis[0])
    for angle in angles:
        axis = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-axis[1], axis[0]])
        angle_ok = abs(directions @ axis) > np.cos(np.deg2rad(14))
        across = centres @ normal
        for anchor in anchors:
            offset = anchor.points.mean(axis=0) @ normal
            error = abs(across-offset)
            accepted = angle_ok & (error <= .31)
            combined = np.where(accepted, scores*(1-.6*error/.31), 0)
            strengths = np.zeros(len(frame_numbers))
            np.maximum.at(strengths, frame_rows, combined)
            winners = np.flatnonzero(accepted & (combined == strengths[frame_rows]))
            _, first = np.unique(frame_rows[winners], return_index=True)
            inliers = winners[first]
            if len(inliers) < max(11, .40*len(frame_numbers)):
                continue
            span = np.ptp(centres[inliers] @ axis)
            if span < max(3., .65*travel):
                continue
            strength = float(strengths.sum())
            if best is None or strength > best[0]:
                best = strength, inliers, axis, normal, offset
    if best is None:
        return None
    _, picks, axis, normal, offset = best
    stations = centres[picks] @ axis
    # At least six longitudinal bins must contain independent evidence.
    bins = np.unique(np.minimum(7, np.int32(8*(stations-stations.min())/np.ptp(stations))))
    if len(bins) < 6:
        return None
    # The source tangent after inertial heading compensation must remain stable along the feature.
    fids = frames[picks]
    local_yaw = np.array([poses[i][2] for i in fids])
    measured = np.arctan2(directions[picks, 1], directions[picks, 0])
    inertial = headings[np.searchsorted(frame_numbers, fids)]
    compensated = measured-local_yaw+inertial
    compensated = .5*np.unwrap(2*compensated)
    by_time = np.argsort(fids)
    groups = np.array_split(compensated[by_time], 5)
    centres_yaw = np.array([np.median(group) for group in groups])
    if np.ptp(centres_yaw) > np.deg2rad(7):
        return None
    selected = [candidates[j] for j in picks]
    points = np.concatenate([row.points for row in selected])
    pixels = np.concatenate([row.pixels for row in selected])
    # Use the long-baseline observed points to seed the shared fit.
    fitted_pts = points-points.mean(axis=0)
    fitted_axis = np.linalg.svd(fitted_pts, full_matrices=False)[2][0]
    fitted_normal = np.array([-fitted_axis[1], fitted_axis[0]])
    errors = points @ fitted_normal-np.median(points @ fitted_normal)
    if direction_distance(fitted_axis, axis) >= np.deg2rad(5) or np.quantile(abs(errors), .90) > .36:
        return None
    return dict(indices=np.repeat(fids, 2), pixels=pixels, points=points,
                axis=fitted_axis, normal=fitted_normal, offset=float(np.median(points @ fitted_normal)),
                frame_count=int(len(selected)), extent=float(np.ptp(points @ fitted_axis)),
                inertial_direction_span_deg=float(np.rad2deg(np.ptp(centres_yaw))),
                initial_rms=float(np.sqrt(np.mean(errors**2))))


def can_pair(a, b):
    if direction_distance(a['axis'], b['axis']) > np.deg2rad(6):
        return False
    axis = weighted_axis(np.stack((a['axis'], b['axis'])), np.array([a['extent'], b['extent']]))
    normal = np.array([-axis[1], axis[0]])
    ranges = [(min(x['points'] @ axis), max(x['points'] @ axis)) for x in (a, b)]
    overlap_start = max(x[0] for x in ranges)
    overlap_end = min(x[1] for x in ranges)
    overlap = overlap_end-overlap_start
    if overlap < max(2.8, .52*min(end-start for start, end in ranges)):
        return False
    mid = .5*(overlap_start+overlap_end)
    offsets = []
    for line in (a, b):
        pts = line['points']
        ranked = np.argsort(abs(pts @ axis-mid))[:max(8, len(pts)//5)]
        offsets.append(np.median(pts[ranked] @ normal))
    width = abs(offsets[0]-offsets[1])
    return 1.45 <= width <= 10


def detect_straight_sections(frames, poses, K, plane_homography):
    """Return repeated source observations of verified straight sections.

    The per-line family shares a direction but each line keeps its own offset.
    Geometry is used only where the original source frames support a persistent tangent.
    """
    detector = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
    invK = np.linalg.inv(K)
    lines = []
    for indices, headings in walking_sections(frames, poses):
        left, right = [], []
        for i in indices:
            matrix = plane_homography(poses[i]) @ invK
            for pixels, points, direction, score, side in source_lines(frames[i].gray, matrix, poses[i], detector):
                pool = left if side < 0 else right
                pool.append(Observation(int(i), pixels, points, direction, score))
        for pool in (left, right):
            line = fit_side(pool, indices, headings, poses)
            if line is not None:
                lines.append(line)
    for i, line in enumerate(lines):
        line['family'] = i
    paired = set()
    for i, a in enumerate(lines):
        if i in paired:
            continue
        candidates = [j for j in range(i+1, len(lines)) if j not in paired and can_pair(a, lines[j])]
        if candidates:
            match = min(candidates, key=lambda j: direction_distance(a['axis'], lines[j]['axis']))
            lines[match]['family'] = a['family']
            paired.update((i, match))
    return lines


def mask_hull(mask):
    """Only the two endpoints of each occupied row can be extreme points."""
    rows = np.flatnonzero(np.any(mask, axis=1))
    if not len(rows):
        return None
    first = mask.argmax(axis=1)[rows]
    last = mask.shape[1]-1-mask[:, ::-1].argmax(axis=1)[rows]
    return cv.convexHull(np.int32(np.c_[np.r_[first, last], np.tile(rows, 2)])).reshape(-1, 2)
