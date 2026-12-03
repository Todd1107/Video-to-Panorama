"""Verify repeat observations across opposite-facing passes on a straight corridor."""

from itertools import combinations

import cv2 as cv
import numpy as np

from .road_loops import GroundView, project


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


def verify_overlap(first, second, matcher):
    a, origin_a = first
    b, origin_b = second
    forward = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
    reverse = matcher.knnMatch(b.descriptors, a.descriptors, k=1)
    pairs = [(p.queryIdx, p.trainIdx) for p, q in forward
             if p.distance < .86*q.distance and reverse[p.trainIdx][0].trainIdx == p.queryIdx]
    if len(pairs) < 13:
        return None
    ai, bi = np.asarray(pairs).T
    left, right = a.pixels[ai], b.pixels[bi]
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
    if not .76 < scale < 1.30 or angle > .15:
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
    correction = np.median(p+origin_a-q-origin_b, axis=0)/SCALE
    station = float(np.mean((p[:, 1]+origin_a[1])/SCALE))
    points = (project(a.image_from_patch, p), project(b.image_from_patch, q),
              project(a.image_from_patch, hold_a), project(b.image_from_patch, hold_b))
    return points, correction, station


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
                verification = verify_overlap(first, second, matcher)
                if verification is not None:
                    candidates.append((i, j, *verification))
        supported = [(i, j, p, v, y) for i, j, p, v, y in candidates
                     if any(i != k and j != l and abs(y-z) < 1.9 and np.linalg.norm(v-w) < .25
                            for k, l, _, w, z in candidates)]
        if len(supported) >= 4 and np.ptp([r[4] for r in supported]) >= 2.5:
            matches.extend((i, j, *p) for i, j, p, _, _ in supported)
    return matches
