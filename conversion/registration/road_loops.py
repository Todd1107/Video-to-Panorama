"""Find nonconsecutive observations of the same pavement in rectified views."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np


PATCH_SIZE = (544, 608)
PATCH_SCALE = 120.0
PATCH_MATRIX = np.array([[PATCH_SCALE, 0, 271.5], [0, PATCH_SCALE, 627.5], [0, 0, 1.]])


@dataclass
class GroundView:
    pixels: np.ndarray
    descriptors: np.ndarray
    image: np.ndarray
    mask: np.ndarray
    image_from_patch: np.ndarray


def project(H, points):
    p = np.column_stack((points, np.ones(len(points)))) @ H.T
    return p[:, :2]/p[:, 2, None]


def ground_view(gray, ground_from_image, sift):
    H = PATCH_MATRIX @ ground_from_image
    inverse = np.linalg.inv(H)
    yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
    ray_depth = ground_from_image[2, 0]*xx + ground_from_image[2, 1]*yy + ground_from_image[2, 2]
    usable = (ray_depth > .23) & (gray > 1)
    valid = cv.warpPerspective(usable.astype(np.uint8)*255, H, PATCH_SIZE, flags=cv.INTER_NEAREST)
    valid = cv.erode(valid, np.ones((7, 7), dtype=np.uint8))
    image = cv.warpPerspective(gray, H, PATCH_SIZE)
    kp, raw = sift.detectAndCompute(image, valid)
    if raw is None or len(raw) < 35:
        return None
    descriptors = np.sqrt(raw/np.maximum(raw.sum(axis=1, keepdims=True), 1e-9)).astype(np.float32)
    return GroundView(np.float32([key.pt for key in kp]), descriptors, image, valid, inverse)


def verify_pair(a, b, verify_matches, matcher):
    # Mutual ratio checks and an independent geometric holdout reject repeated patterns.
    forward = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
    reverse = matcher.knnMatch(b.descriptors, a.descriptors, k=2)
    reciprocal = {(first.trainIdx, first.queryIdx) for first, second in reverse
                  if first.distance < .82*second.distance}
    matches = [(first.queryIdx, first.trainIdx) for first, second in forward
               if first.distance < .80*second.distance and (first.queryIdx, first.trainIdx) in reciprocal]
    if len(matches) < 38:
        return None
    ia, ib = np.asarray(matches).T
    found = verify_matches(a.pixels[ia], b.pixels[ib], strict=True)
    if found is None:
        return None
    p, q, hp, hq, count = found
    # Perspective changes remain possible, but the rectified patches must admit a plausible local similarity.
    similarity, shape = cv.estimateAffinePartial2D(p, q, method=cv.RANSAC, ransacReprojThreshold=5.5)
    if similarity is None or shape.sum() < .67*len(p):
        return None
    scale = np.linalg.norm(similarity[:, 0])
    if not .62 < scale < 1.62:
        return None
    H, _ = cv.findHomography(p, q, 0)
    if H is None:
        return None
    area = min(cv.contourArea(cv.convexHull(p)), cv.contourArea(cv.convexHull(q)))
    if area < 3000:
        return None
    # Check image texture around the inliers as well as point locations.
    warped = cv.warpPerspective(a.image, H, PATCH_SIZE)
    valid = cv.warpPerspective(a.mask, H, PATCH_SIZE, flags=cv.INTER_NEAREST) & b.mask
    a_high = warped.astype(np.float32)-cv.GaussianBlur(warped, (0, 0), 2.2)
    b_high = b.image.astype(np.float32)-cv.GaussianBlur(b.image, (0, 0), 2.2)
    scores = []
    for x, y in np.rint(q).astype(int):
        if not (11 <= x < PATCH_SIZE[0]-11 and 11 <= y < PATCH_SIZE[1]-11):
            continue
        region = np.s_[y-10:y+11, x-10:x+11]
        keep = valid[region] != 0
        if keep.mean() < .90:
            continue
        r, s = a_high[region][keep], b_high[region][keep]
        norm = np.linalg.norm(r)*np.linalg.norm(s)
        if norm > 80:
            scores.append(float(r @ s/norm))
    if len(scores) < 12 or np.median(scores) < .48:
        return None
    return (project(a.image_from_patch, p), project(b.image_from_patch, q),
            project(a.image_from_patch, hp), project(b.image_from_patch, hq), count)


def find_revisits(frames, ids, ground_homographies, verify_matches, minimum_seconds=3.0):
    """Retrieve by appearance globally. Odometry proximity is not a prerequisite."""
    from ..pipeline import worker_count

    def rectify(i):
        sift = cv.SIFT_create(nfeatures=800, contrastThreshold=.010, edgeThreshold=10)
        return ground_view(frames[i].gray, ground_homographies[i], sift)

    sampled = []
    previous = -np.inf
    for i in ids:
        if frames[i].t-previous < .37:
            continue
        previous = frames[i].t
        sampled.append(i)
    with ThreadPoolExecutor(max_workers=worker_count()) as pool:
        views = {i: v for i, v in zip(sampled, pool.map(rectify, sampled)) if v is not None}
    if len(views) < 4:
        return []
    descriptors = np.vstack([view.descriptors for view in views.values()])
    owners = np.concatenate([np.full(len(view.descriptors), i, dtype=int) for i, view in views.items()])
    times = np.asarray([frame.t for frame in frames])
    index = cv.flann_Index(descriptors, dict(algorithm=1, trees=4))
    matcher = cv.BFMatcher(cv.NORM_L2)
    verified = []
    for j, view in views.items():
        if times[j]-times[ids[0]] < minimum_seconds:
            continue
        stride = max(1, len(view.descriptors)//180)
        locations, distances = index.knnSearch(view.descriptors[::stride].copy(), 20, params=dict(checks=40))
        votes = Counter()
        for hits, errors in zip(locations, distances):
            eligible = (hits >= 0) & (times[owners[hits]] <= times[j]-minimum_seconds) & (errors < .19)
            for i in set(owners[hits[eligible][:5]]):
                votes[int(i)] += 1
        tried = []
        for i, vote in votes.most_common():
            if vote < 8 or len(tried) >= 9:
                break
            if any(abs(times[i]-times[k]) < .55 for k in tried):
                continue
            tried.append(i)
            result = verify_pair(views[i], view, verify_matches, matcher)
            if result is not None:
                verified.append((i, j, result))
    return verified
