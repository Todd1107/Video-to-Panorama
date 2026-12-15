"""Synthetic opposite passes with known ground truth and no curb annotations."""

from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

from conversion.pipeline import plane_h, points_h
from conversion.registration.road_crossing import find_return_matches
from conversion.registration.road_passes import opposite_links, refine_passes


def scene(shared, side, periodic=False):
    rng = np.random.default_rng(42)
    K = np.array([[310., 0., 179.5], [0., 310., 239.5], [0., 0., 1.]])
    ground_to_tex = np.array([[100., 0., 450.], [0., 100., 1600.], [0., 0., 1.]])
    frames, poses, actual = [], {}, {}
    for leg in (0, 1):
        if not leg or not shared:
            if periodic:
                tile = rng.integers(0, 256, (40, 45), dtype=np.uint8)
                noise = np.tile(tile, (50, 20))
            else:
                noise = rng.integers(0, 256, (2000, 900), dtype=np.uint8)
            texture = cv.GaussianBlur(noise, (5, 5), 1.)
        for k in range(30):
            i = len(frames)
            y = -k*.35 if not leg else -11.+k*.35
            pose = np.array([side*leg*1.5, y, leg*np.pi, 0., .72, 0.])
            actual[i] = plane_h(pose)@np.linalg.inv(K)
            gray = cv.warpPerspective(texture, ground_to_tex@actual[i], (360, 480),
                                      flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
            frames.append(SimpleNamespace(t=i*.22+leg*3., imu_heading=pose[2], gray=gray))
            if leg:
                # Accumulated heading error would prevent the two axes being paired.
                angle = side*np.deg2rad(11.)
                c, s = np.cos(angle), np.sin(angle)
                pose[:2] = np.array([[c, -s], [s, c]])@pose[:2]+[side*1.2, -.7]
                pose[2] += angle
            poses[i] = pose
    return frames, poses, K, actual


def passes(shared, side, periodic=False):
    frames, poses, K, actual = scene(shared, side, periodic)
    return find_return_matches(frames, poses, K, plane_h), actual


class TestReturnMatches(unittest.TestCase):
    def test_opposite_directions_with_drift(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                matches, actual = passes(True, side)
                self.assertGreaterEqual(len({m[0] for m in matches}), 8)
                errors = np.concatenate([
                    np.linalg.norm(points_h(actual[i], p)-points_h(actual[j], q), axis=1)
                    for i, j, _, _, p, q in matches
                ])
                self.assertLess(np.percentile(errors, 90), .05)

    def test_separate_roads(self):
        matches, _ = passes(False, 1)
        self.assertFalse(matches)

    def test_periodic_texture_without_unique_landmarks(self):
        matches, _ = passes(True, 1, periodic=True)
        self.assertFalse(matches)

    def test_short_passes_with_uneven_turn_intervals(self):
        order = list(range(15)) + list(range(30, 45)) + list(range(15))
        for shared, periodic in [(True, False), (False, False), (True, True)]:
            with self.subTest(shared=shared, periodic=periodic):
                frames, poses, K, actual = scene(shared, 1, periodic)
                views = [SimpleNamespace(t=j*.26 + (0., 2., 7.)[j//15], gray=frames[i].gray)
                         for j, i in enumerate(order)]
                path = {j: poses[i] for j, i in enumerate(order)}
                transforms = {i: plane_h(p)@np.linalg.inv(K) for i, p in path.items()}
                links = opposite_links(views, path, transforms)
                if periodic or not shared:
                    self.assertFalse(links)
                    continue
                self.assertEqual({q.second//15 for q in links}, {1, 2})
                errors = np.concatenate([
                    np.linalg.norm(points_h(actual[order[q.first]], q.left)
                                   - points_h(actual[order[q.second]], q.right), axis=1)
                    for q in links
                ])
                self.assertLess(np.percentile(errors, 90), .05)

    def test_no_revisit_preserves_poses(self):
        frames, poses, K, _ = scene(False, 1)
        straight = {i: poses[i] for i in range(15)}
        result, report = refine_passes(frames[:15], K, straight, [], np.ones_like(frames[0].gray))
        self.assertIs(result, straight)
        self.assertFalse(report['applied'])
