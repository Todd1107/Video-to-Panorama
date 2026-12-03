"""Measure pavement overlap when the camera observes it from different headings."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .road_geometry import project


@dataclass
class Overlap:
    first: int
    second: int
    left: np.ndarray
    right: np.ndarray
    held_left: np.ndarray
    held_right: np.ndarray
    shift: np.ndarray


class GroundView:
    """Tight ground raster with locally normalized texture for exposure changes."""

    scale = 200.

    def __init__(self, gray, transform, mask, bounds):
        corners = project(transform, bounds)*self.scale
        self.low = np.floor(corners.min(axis=0)).astype(int)-2
        self.high = np.ceil(corners.max(axis=0)).astype(int)+3
        to_raster = np.array([[self.scale, 0, -self.low[0]], [0, self.scale, -self.low[1]], [0, 0, 1.]])
        warp = to_raster@transform
        self.inverse = np.linalg.inv(warp)
        size = tuple(self.high-self.low)
        self.mask = cv.erode(cv.warpPerspective(mask, warp, size, flags=cv.INTER_NEAREST),
                             np.ones((13, 13), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
        ground = cv.warpPerspective(gray, warp, size).astype(np.float32)
        smooth = cv.GaussianBlur(ground, (0, 0), .75)
        detail = smooth-cv.GaussianBlur(smooth, (0, 0), 3.)
        deviation = np.sqrt(cv.GaussianBlur(detail*detail, (0, 0), 3.))
        self.image = np.clip(128+27*detail/np.maximum(deviation, 4.), 0, 255).astype(np.uint8)

    def intersection(self, other):
        low, high = np.maximum(self.low, other.low), np.minimum(self.high, other.high)
        if min(high-low) < 45:
            return None
        ax, ay = low-self.low
        bx, by = low-other.low
        w, h = high-low
        a, b = np.s_[ay:ay+h, ax:ax+w], np.s_[by:by+h, bx:bx+w]
        mask = self.mask[a] & other.mask[b]
        area = cv.countNonZero(mask)
        if area < 2700:
            return None
        return area, low, self.image[a], other.image[b], mask


def patch_agreement(a, b, left, right):
    values = []
    unique = 0
    h, w = a.shape
    for (x, y), (u, v) in zip(np.rint(left).astype(int), np.rint(right).astype(int)):
        if min(x, y, u, v) < 6 or max(x, u)+6 >= w or max(y, v)+6 >= h:
            continue
        first = a[y-6:y+7, x-6:x+7]
        second = b[v-6:v+7, u-6:u+7]
        if first.std()*second.std()*first.size <= 1000:
            continue
        x0, x1 = max(0, u-38), min(w, u+39)
        y0, y1 = max(0, v-38), min(h, v+39)
        scores = cv.matchTemplate(b[y0:y1, x0:x1], first, cv.TM_CCOEFF_NORMED)
        cx, cy = u-x0-6, v-y0-6
        score = float(scores[cy, cx])
        values.append(score)
        cv.circle(scores, (cx, cy), 5, -1., -1)
        unique += score >= float(scores.max())+.08
    return len(values) >= 8 and unique >= max(5, .45*len(values)) and np.median(values) >= .50


def find_turn_overlap(frames, poses, transforms, turns, valid, ground_mask, step_tracks, verify_matches):
    """Find ground patches witnessed by both legs, including oblique views inside a turn."""
    groups = []
    grid = np.ogrid[:valid.shape[0], :valid.shape[1]]
    for turn in turns:
        start, end = turn['start_seconds'], turn['end_seconds']
        ids = []
        for i in sorted(poses):
            t = frames[i].t
            if start-12. <= t <= end+12.:
                stride = .14 if start-.8 <= t <= end+.8 else .32
                if not ids or t-frames[ids[-1]].t >= stride:
                    ids.append(i)
        views = {}
        for i in ids:
            mask = ground_mask(valid, grid, transforms[i][2], .34)
            points = cv.findNonZero(mask)
            if points is not None:
                bounds = cv.convexHull(points).reshape(-1, 2)
                views[i] = GroundView(frames[i].gray, transforms[i], mask, bounds)
        pairs = []
        for j, target in views.items():
            if frames[j].t < start-.8:
                continue
            candidates = []
            for i, source in views.items():
                if (i >= j or frames[j].t-frames[i].t < 1. or frames[i].t > end+.8 or
                        np.cos(poses[i][2]-poses[j][2]) > -.22 or
                        np.linalg.norm(poses[i][:2]-poses[j][:2]) > 5.):
                    continue
                region = source.intersection(target)
                if region is not None:
                    candidates.append((i, region))
            tried = []
            for i, (_, low, a, b, mask) in sorted(candidates, key=lambda row: -row[1][0]):
                if len(tried) >= 8:
                    break
                if any(abs(frames[i].t-frames[k].t) < .16 for k in tried):
                    continue
                tried.append(i)
                seeds = cv.goodFeaturesToTrack(a, 300, .016, 10, mask=mask, blockSize=5)
                if seeds is None or len(seeds) < 28:
                    continue
                seeds = seeds.reshape(-1, 2)
                tracks = step_tracks(a, b, [(i, seeds, seeds)], mask)
                match = verify_matches(*tracks[0][1:], strict=True) if tracks else None
                if match is None:
                    continue
                left, right, ha, hb, _ = match
                shift = np.median(left-right, axis=0)/target.scale
                if np.linalg.norm(shift) > .18 or not patch_agreement(a, b, ha, hb):
                    continue
                source = views[i]
                pairs.append(Overlap(i, j, project(source.inverse, left+low-source.low),
                                     project(target.inverse, right+low-target.low),
                                     project(source.inverse, ha+low-source.low),
                                     project(target.inverse, hb+low-target.low), shift))
        # A repeated paving pattern can pass a pairwise test. Require another
        # viewpoint on each side with a consistent offset in the ground plane.
        groups.append([item for item in pairs if any(
            item.first != other.first and item.second != other.second and
            abs(frames[item.first].t-frames[other.first].t) <= 1.4 and
            abs(frames[item.second].t-frames[other.second].t) <= 1.4 and
            np.linalg.norm(item.shift-other.shift) <= .055 for other in pairs)])
    return groups
