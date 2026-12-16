"""Known boundaries and cross-view points in a synthetic ground coordinate system."""

import unittest
from types import SimpleNamespace

import numpy as np

from conversion.pipeline import plane_h, points_h
from conversion.registration.road_corridor import candidate_pair, corridor_fit, refine_corridor
from conversion.registration.road_turn_overlap import Overlap


def scene(scale_rate, taper=0.0):
    K = np.diag([300.0, 300.0, 1.0])
    poses, records, pairs, edges = {}, [], [], []
    rng = np.random.default_rng(72)
    for i, x in enumerate(np.linspace(0.0, 6.0, 36)):
        pose = np.array([x, 0.0, 0.0, scale_rate * x, np.pi / 2, 0.0])
        poses[i] = pose
        truth = pose.copy()
        truth[3] = 0.0
        for side in (-1.0, 1.0):
            stations = np.array([x - 0.28, x + 0.28])
            world = np.c_[stations, side * (1.35 + taper * stations)]
            pixels = points_h(K @ np.linalg.inv(plane_h(truth)), world)
            measured = points_h(plane_h(pose) @ np.linalg.inv(K), pixels)
            records.append((i, pixels, measured, np.array([0.0, side])))
        if i:
            world = [x, 0] + rng.uniform(-0.5, 0.5, (36, 2))
            first = truth.copy()
            first[0] = poses[i - 1][0]
            a, b = [points_h(np.linalg.inv(plane_h(p)), world) for p in (first, truth)]
            edges.append(
                SimpleNamespace(
                    kind='temporal',
                    i=i - 1,
                    j=i,
                    left=a[:24],
                    right=b[:24],
                    held_left=300 * a[24:],
                    held_right=300 * b[24:],
                )
            )
        if i >= 5:
            first = truth.copy()
            first[0] = poses[i - 5][0]
            a, b = [points_h(K @ np.linalg.inv(plane_h(p)), world) for p in (first, truth)]
            pairs.append(Overlap(i - 5, i, a[:24], b[:24], a[24:], b[24:], np.zeros(2)))
    return poses, K, edges, records, pairs, set(range(6, 36, 4))


class TestCorridor(unittest.TestCase):
    def test_same_side_contacts_do_not_pin_longitudinal_motion(self):
        from conversion.registration.road_boundaries import nearby_contacts

        along = np.arange(32)*.2
        points = np.c_[along, np.zeros_like(along)]
        samples = np.vstack([points, points+[.03, .04], points+[.04, .03]])
        views = np.repeat([0, 3, 6], len(points))
        sides = np.zeros(len(samples))
        normal = np.array([0., 1.])
        a, b, _ = nearby_contacts(samples, views, sides, normal)
        self.assertEqual(len(a), len(points))
        self.assertEqual(len(np.unique(np.r_[a, b])), 2*len(a))
        self.assertTrue(np.all(views[a] != views[b]))
        self.assertIsNone(nearby_contacts(samples, views, views, normal))
        self.assertIsNone(nearby_contacts(samples, sides, sides, normal))
        samples[:, 1] += .1 * views
        self.assertIsNone(nearby_contacts(samples, views, sides, normal))

    def test_boundary_fit_requires_independent_matches(self):
        from conversion.registration.road_boundaries import fit_boundaries

        poses, K, edges, records, pairs, _ = scene(0.033)
        args = poses, K, edges, np.array([0., 1.]), records
        self.assertIs(fit_boundaries(*args, [])[0], poses)
        corrected, report = fit_boundaries(*args, pairs)
        self.assertTrue(report['applied'], report)
        self.assertIsNot(corrected, poses)
        self.assertTrue(np.all(np.array(report['after']) < report['before']))
        self.assertLess(report['cross_heights'][1][1], report['cross_heights'][0][1])

    def test_parallel_sides_need_shared_extent_and_direction(self):
        from conversion.registration.road_boundaries import parallel_sides

        h = {i: np.eye(3) for i in range(20)}
        def side(y, start=0, slope=0):
            x = np.linspace(start, start + 8, len(h))
            return dict(indices=list(h), pixels=np.c_[x, y + slope*x])
        self.assertIsNotNone(parallel_sides([side(0), side(3)], h))
        self.assertIsNone(parallel_sides([side(0), side(3, start=6)], h))
        self.assertIsNone(parallel_sides([side(0), side(3, slope=.1)], h))

    def test_mask_hull_matches_dense_pixels(self):
        import cv2 as cv
        from conversion.registration.road_geometry import mask_hull

        rng = np.random.default_rng(14)
        for density in (0., .001, .25, 1.):
            mask = np.uint8(rng.random((80, 95)) < density)*255
            hull = mask_hull(mask)
            if mask.any():
                expected = cv.convexHull(cv.findNonZero(mask)).reshape(-1, 2)
                self.assertEqual(set(map(tuple, hull)), set(map(tuple, expected)))
            else:
                self.assertIsNone(hull)

    def test_scale_drift(self):
        args = scene(0.033)
        corrected, diagnostics = corridor_fit(*args)
        self.assertTrue(diagnostics['applied'], diagnostics)
        self.assertLess(abs(corrected[35][3]), 0.07)
        self.assertLess(diagnostics['cross_heights'][1][1], diagnostics['cross_heights'][0][1])

    def test_real_taper_at_stable_height(self):
        args = scene(0.0, 0.05)
        self.assertIsNotNone(candidate_pair(args[3]))
        result, diagnostics = corridor_fit(*args)
        self.assertIs(result, args[0])
        self.assertFalse(diagnostics['applied'])

    def test_one_sided_or_disjoint_boundaries(self):
        records = scene(0.03)[3]
        self.assertIsNone(candidate_pair(records[::2]))
        self.assertIsNone(candidate_pair(records[:32:2] + records[39::2]))

    def test_stable_scale_skips_video_decode(self):
        poses, K, edges, *_ = scene(0.0)
        result, diagnostics = refine_corridor([], K, poses, edges, None, lambda _: self.fail())
        self.assertIs(result, poses)
        self.assertFalse(diagnostics['applied'])

    def test_conflicting_held_matches_veto_straightening(self):
        poses, K, edges, records, pairs, reserve = scene(0.033)
        for q in pairs:
            if q.second in reserve:
                # Held observations support the original camera geometry.
                transform = K @ np.linalg.solve(plane_h(poses[q.second]), plane_h(poses[q.first]))
                q.held_right = points_h(transform @ np.linalg.inv(K), q.held_left)
        result, diagnostics = corridor_fit(poses, K, edges, records, pairs, reserve)
        self.assertIn('cross_heights', diagnostics)
        self.assertFalse(diagnostics['applied'])
        self.assertIs(result, poses)

    def test_recheck_rejects_local_gain_with_worse_loop(self):
        from unittest.mock import patch
        from conversion.pipeline import recheck_turn_contacts

        poses, K, edges, *_ = scene(0.0)
        edges[-1].kind = 'loop_closure'
        changed = {i: p.copy() for i, p in poses.items()}
        changed[max(poses)][0] += 0.2
        evaluation = dict(
            pass_alignment=dict(applied=True),
            corridor=dict(applied=False),
            turn_overlap=[dict(start_frame=5, curb_contact=dict(applied=False, tested_contacts=2))],
        )
        improved = dict(
            applied=True,
            tested_contacts=2,
            turn_overlap_median_p90_ground_units=dict(before=[0.05, 0.08], after=[0.02, 0.04]),
        )
        with patch(
            'conversion.registration.road_geometry.detect_straight_sections', return_value=[{}, {}]
        ), patch(
            'conversion.pipeline.refine_turn_overlap', return_value=(changed, [dict(curb_contact=improved)])
        ):
            result = recheck_turn_contacts([], K, poses, edges, None, lambda _: [], evaluation)
        self.assertIs(result, poses)
        self.assertFalse(evaluation['turn_contact_recheck']['applied'])
        self.assertIn('loop_closure_px', evaluation['turn_contact_recheck'])
