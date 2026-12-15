"""Verify repeat observations across opposite-facing passes on a straight corridor."""

from functools import lru_cache
from itertools import combinations

import cv2 as cv
import numpy as np

from .road_loops import GroundView, project
from .road_geometry import walking_sections


SCALE = 142.8


def corridor_view(frame, H, to_corridor, limits, sift, contrast):
    y, x = np.ogrid[:frame.gray.shape[0], :frame.gray.shape[1]]
    allowed = (H[2, 0]*x+H[2, 1]*y+H[2, 2] >= .175) & (frame.gray > 1)
    pixels = cv.findNonZero(allowed.astype(np.uint8))
    if pixels is None:
        return None
    transform = to_corridor@H
    border = project(transform, cv.convexHull(pixels).reshape(-1, 2))
    lo = np.floor(border.min(axis=0)).astype(int)-1
    hi = np.ceil(border.max(axis=0)).astype(int)+2
    lo[0] = max(lo[0], int(np.floor(limits[0])))
    hi[0] = min(hi[0], int(np.ceil(limits[1])))
    size = hi-lo
    if np.any(size < 24) or np.prod(size) > 1_400_000:
        return None
    local = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.]])@transform
    image = cv.warpPerspective(frame.gray, local, tuple(size))
    mask = cv.warpPerspective(allowed.astype(np.uint8)*255, local, tuple(size), flags=cv.INTER_NEAREST)
    mask = cv.erode(mask, np.ones((9, 9), np.uint8))
    keypoints, raw = sift.detectAndCompute(contrast.apply(image), mask)
    if raw is None or len(raw) < 14:
        return None
    return GroundView(np.float32([k.pt for k in keypoints]), raw, image, mask, np.linalg.inv(local)), lo


def verify_overlap(a, b, matcher, origins=None, *, max_angle=.15):
    forward = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
    reverse = matcher.knnMatch(b.descriptors, a.descriptors, k=1)
    pairs = [(p.queryIdx, p.trainIdx) for p, q in forward
             if p.distance < .86*q.distance and reverse[p.trainIdx][0].trainIdx == p.queryIdx]
    if len(pairs) < 13:
        return None
    ai, bi = np.asarray(pairs).T
    left, right = a.pixels[ai], b.pixels[bi]
    if origins is not None:
        origin_a, origin_b = origins
        near = np.linalg.norm(left+origin_a-right-origin_b, axis=1) < 3.5*SCALE
        left, right = left[near], right[near]
    if len(left) < 13:
        return None
    held = np.arange(len(left)) % 4 == 1
    warp, inlier = cv.estimateAffinePartial2D(left[~held], right[~held], method=cv.RANSAC,
                                           ransacReprojThreshold=3., maxIters=2000)
    if warp is None or inlier.sum() < 9:
        return None
    scale = np.linalg.norm(warp[:, 0])
    angle = abs(np.arctan2(warp[1, 0], warp[0, 0]))
    if not .76 < scale < 1.30 or angle > max_angle:
        return None
    hold_error = np.linalg.norm(cv.transform(left[held][None], warp)[0]-right[held], axis=1)
    check = hold_error < 4.1
    if check.sum() < 3 or check.sum() < .45*held.sum():
        return None
    p, q = left[~held][inlier.ravel() != 0], right[~held][inlier.ravel() != 0]
    if min(cv.contourArea(cv.convexHull(p)), cv.contourArea(cv.convexHull(q))) < 240:
        return None
    warped = cv.warpAffine(a.image, warp, b.image.shape[::-1])
    overlap = cv.warpAffine(a.mask, warp, b.image.shape[::-1], flags=cv.INTER_NEAREST) & b.mask
    high = [im.astype(np.float32)-cv.GaussianBlur(im, (0, 0), 2.) for im in (warped, b.image)]
    scores = []
    for x, y in np.rint(q).astype(int):
        if x < 9 or y < 9 or x+9 >= b.image.shape[1] or y+9 >= b.image.shape[0]:
            continue
        sl = np.s_[y-8:y+9, x-8:x+9]
        mask = overlap[sl] > 0
        if mask.mean() < .9:
            continue
        u, v = (im[sl][mask] for im in high)
        norm = np.linalg.norm(u)*np.linalg.norm(v)
        if norm > 35:
            scores.append(float(u@v/norm))
    if len(scores) < 7 or np.median(scores) < .34:
        return None
    hold_a, hold_b = left[held][check], right[held][check]
    points = (project(a.image_from_patch, p), project(b.image_from_patch, q),
              project(a.image_from_patch, hold_a), project(b.image_from_patch, hold_b))
    if origins is None:
        return points
    correction = np.median(p+origin_a-q-origin_b, axis=0)/SCALE
    station = float(np.mean((p[:, 1]+origin_a[1])/SCALE))
    return points, correction, station


def leg_view(gray, H, pose, axis, side, forward, sift, contrast):
    """Rectify the inward half of a pass in its own travel coordinates."""
    across = np.array([-axis[1], axis[0]])
    basis = np.stack((across, axis))
    # Use local height only for descriptor extraction. Recover original image
    # coordinates for the fit, including any real change of camera height.
    linear = 128.*np.exp(-pose[3])*basis
    centre = np.array([208.-160.*np.clip(side, -1., 1.), 4. if forward else 604.])
    warp = np.vstack((np.column_stack((linear, centre-linear@pose[:2])), [0., 0., 1.]))@H
    image = cv.warpPerspective(gray, warp, (416, 608))
    mask = cv.erode(np.uint8(image > 1)*255, np.ones((17, 17), np.uint8),
                    borderType=cv.BORDER_CONSTANT, borderValue=0)
    keys, raw = sift.detectAndCompute(contrast.apply(image), mask)
    if raw is None or len(keys) < 14:
        return None
    descriptors = np.sqrt(raw/np.maximum(1., raw.sum(axis=1, keepdims=True)))
    return GroundView(np.float32([k.pt for k in keys]), descriptors, image, mask, np.linalg.inv(warp))


def find_return_matches(frames, poses, K, plane_h):
    """Recover opposite passes even when accumulated drift breaks curb pairing."""
    runs = []
    for ids, headings in walking_sections(frames, poses, min_duration=2.8, min_samples=7):
        xy = np.array([poses[i][:2] for i in ids])
        direction = xy[-1]-xy[0]
        length = np.linalg.norm(direction)
        if length < 2.5:
            continue
        axis = direction/length
        yaw = np.median(np.unwrap([poses[i][2] for i in ids]))
        if axis @ [np.sin(yaw), -np.cos(yaw)] > .75:
            runs.append((ids, xy, axis, np.median(headings)))
    inverse = np.linalg.inv(K)
    sift = cv.SIFT_create(900, contrastThreshold=.006)
    contrast = cv.createCLAHE(3., (10, 14))
    matcher = cv.BFMatcher()
    matches = []
    for (a, xy, axis, heading), (b, uv, reverse, other) in combinations(runs, 2):
        if axis@reverse > -.85 or np.cos(heading-other) > -.8:
            continue
        along = axis-reverse
        along /= np.linalg.norm(along)
        across = np.array([-along[1], along[0]])
        separation = (np.median(uv, axis=0)-np.median(xy, axis=0))@across
        if abs(separation) > 7.:
            continue
        # Both views look forward. For one patch to be seen twice the stations
        # differ by the sum of the two viewing distances plus drift. Search a
        # sliding interval instead of constructing a full pairwise matrix.
        stations = uv@along
        order = np.argsort(stations)
        low = np.searchsorted(stations[order], xy@along-2., side='right')
        high = np.searchsorted(stations[order], xy@along+11.)
        pairs = ((int(i), int(b[v])) for i, start, stop in zip(a, low, high)
                 for v in sorted(order[start:stop]))
        transforms = {i: plane_h(poses[i])@inverse for i in (*a, *b)}

        @lru_cache(maxsize=64)
        def view(k, forward):
            return leg_view(frames[k].gray, transforms[k], poses[k], axis if forward else -reverse,
                            separation if forward else -separation, forward, sift, contrast)

        candidates = []
        for i, j in pairs:
            if frames[j].t-frames[i].t < 5.:
                continue
            first, second = view(i, True), view(j, False)
            if first is None or second is None:
                continue
            points = verify_overlap(first, second, matcher)
            if points is None:
                continue
            p, q = (project(transforms[k], pts) for k, pts in zip((i, j), points[:2]))
            shift = np.median(p-q, axis=0)
            candidates.append((i, j, points, shift, np.median(p@along)))
        # Require independent views on both legs, coherent drift at nearby
        # stations and evidence spread along the road. Cap each query's vote.
        best, backward = {}, {}
        for i, j, points, shift, station in candidates:
            if not any(i != k and j != l and abs(station-z) < 1.9 and np.linalg.norm(shift-w) < .25
                       for k, l, _, w, z in candidates):
                continue
            if i not in best or len(points[0]) > len(best[i][1][0]):
                best[i] = j, points, station
            if j not in backward or len(points[0]) > len(backward[j][1][0]):
                backward[j] = i, points, station
        if len(best) < 8 or len(backward) < 5:
            continue
        chosen = {(i, j): (points, z) for i, (j, points, z) in best.items()}
        # Short passes may all match best against the same few reverse views.
        if len({j for i, j in chosen}) < 5 or np.ptp([z for _, z in chosen.values()]) < 2.5:
            chosen.update({(i, j): (points, z) for j, (i, points, z) in backward.items()})
        if np.ptp([z for _, z in chosen.values()]) >= 2.5:
            matches.extend((i, j, *points) for (i, j), (points, _) in chosen.items())
    return matches


def find_cross_heading_matches(frames, poses, K, plane_h, sections):
    """Search inside repeated, opposite-facing straight sections, using real texture only."""
    sift = cv.SIFT_create(1300, contrastThreshold=.008, edgeThreshold=13)
    contrast = cv.createCLAHE(2., (12, 12))
    matcher = cv.BFMatcher()
    inverse = np.linalg.inv(K)
    matches = []
    for a, b in combinations(sections, 2):
        if a['family'] != b['family']:
            continue
        ia, ib = np.unique(a['indices']), np.unique(b['indices'])
        heading_a, heading_b = [np.median(np.unwrap([poses[i][2] for i in group])) for group in (ia, ib)]
        if np.cos(heading_a-heading_b) > -.65:
            continue
        axis = a['axis']
        across = np.array([-axis[1], axis[0]])
        bounds = np.sort([np.median(s['points']@across)*SCALE for s in (a, b)])
        bounds = [bounds[0]+.16*np.ptp(bounds), bounds[1]-.16*np.ptp(bounds)]
        matrix = np.vstack((np.r_[SCALE*across, 0], np.r_[SCALE*axis, 0], [0., 0., 1.]))
        groups = []
        for chosen in (ia, ib):
            group = {}
            for i in chosen:
                view = corridor_view(frames[i], plane_h(poses[i])@inverse, matrix, bounds, sift, contrast)
                if view is not None:
                    group[i] = view
            groups.append(group)
        candidates = []
        for i, first in groups[0].items():
            for j, second in groups[1].items():
                if abs(frames[i].t-frames[j].t) < 5 or abs((poses[i][:2]-poses[j][:2])@axis) > 4.5:
                    continue
                verification = verify_overlap(first[0], second[0], matcher, (first[1], second[1]))
                if verification is not None:
                    candidates.append((i, j, *verification))
        supported = [(i, j, p, v, y) for i, j, p, v, y in candidates
                     if any(i != k and j != l and abs(y-z) < 1.9 and np.linalg.norm(v-w) < .25
                            for k, l, _, w, z in candidates)]
        if len(supported) >= 4 and np.ptp([r[4] for r in supported]) >= 2.5:
            matches.extend((i, j, *p) for i, j, p, _, _ in supported)
    return matches
