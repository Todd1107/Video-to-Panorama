"""Check that edge enhancement respects source colours and support."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from conversion.rendering.road_raster import DetailTiles, bounded_cubic, coherent_winners


class TestRaster(unittest.TestCase):
    def test_curb_preference_only_changes_oblique_scores_in_band(self):
        from conversion.rendering.road_raster import curb_preference

        score = np.ones((200, 200), np.float32)
        h = np.diag([100., 100., 1.])
        line = dict(normal=[0., 1.], offset=1., extent=[-1.25, -.75])
        curb_preference(score, (0, 0), h, np.array([0., .8, 0., 0.]), [line])
        np.testing.assert_array_equal(score, 1.)
        curb_preference(score, (0, 0), h, np.array([0., 4., 0., 0.]), [line])
        self.assertLess(score[100, 100], .3)
        self.assertTrue(np.all(score > 0))
        self.assertEqual(score[100, 0], 1.)
        self.assertEqual(score[0, 100], 1.)
        rotated = np.array([[0., 100., 0.], [100., 0., 0.], [0., 0., 1.]])
        patch = np.ones((70, 60), np.float32)
        curb_preference(patch, (70, 90), rotated, np.array([0., 4., 0., 0.]), [line])
        np.testing.assert_allclose(patch, score.T[90:160, 70:130])

    def test_seam_votes_on_partial_support_match_reference(self):
        rng = np.random.default_rng(7)
        scores = rng.random((62, 91), dtype=np.float32)
        scores[scores < .28] = 0
        new = rng.random(scores.shape, dtype=np.float32)
        valid = rng.random(scores.shape) > .2
        overlap = valid & (scores > 0)
        wins = valid & (new > scores)
        votes = np.where(overlap, np.where(wins, 1, -1), 0).astype(np.int16)
        margin = cv.boxFilter(votes, -1, (9, 9), normalize=False, borderType=cv.BORDER_CONSTANT)
        close = overlap & (np.minimum(scores, new) >= .85*np.maximum(scores, new))
        wins[close & (margin >= 9)] = True
        wins[close & (margin <= -9)] = False
        np.testing.assert_array_equal(coherent_winners(scores, new, valid), wins)

    def test_shifted_crack_does_not_gain_a_second_edge_from_a_score_spike(self):
        old = np.full((24, 24), 160, np.uint8)
        old[:, 9] = 40
        new = np.roll(old, 3, axis=1)
        scores = np.ones(old.shape, np.float32)
        incoming = scores*.96
        incoming[:, 12] = 1.03
        wins = coherent_winners(scores, incoming, scores > 0)
        result = np.where(wins, new, old)
        np.testing.assert_array_equal(result, old)

    def test_detail_bounds(self):
        source = np.random.default_rng(17).integers(0, 256, (40, 40, 3), dtype=np.uint8)
        v, u = np.mgrid[3:35, 3:35].astype(np.float32) + .5
        valid = np.ones(u.shape, bool)
        valid[12:16, 11:14] = False
        samples = np.zeros((*u.shape, 3), np.uint8)
        bounded_cubic(source, u, v, valid, samples)
        neighbours = np.stack([source[y:y+32, x:x+32] for y in (3, 4) for x in (3, 4)])
        before = np.clip(cv.remap(source, u, v, cv.INTER_CUBIC),
                         neighbours.min(0), neighbours.max(0))
        delta = cv.absdiff(samples, before)
        self.assertFalse(samples[~valid].any())
        # A partial neighbourhood now contributes, but missing samples must
        # not affect the result, whatever their projected colours would be.
        alt = samples.copy()
        alt[~valid] = 255
        bounded_cubic(source, u, v, valid, alt)
        np.testing.assert_array_equal(alt[valid], samples[valid])
        self.assertGreater(delta[valid].max(), 0)
        self.assertLessEqual(delta[valid].max(), 4)
        self.assertTrue((samples[valid] >= neighbours.min(0)[valid]).all())
        self.assertTrue((samples[valid] <= neighbours.max(0)[valid]).all())

    def test_bilinear_border_excludes_unobserved_colours(self):
        source = np.full((20, 20, 3), 140, np.uint8)
        v, u = np.mgrid[2:16, 2:16].astype(np.float32) + .5
        valid = u < 9
        source[:, 10:] = 0
        samples = cv.remap(source, u, v, cv.INTER_LINEAR)
        bounded_cubic(source, u, v, u < 8, samples, valid)
        self.assertTrue(np.all(samples[valid] == 140))

    def test_seam_votes_across_tiles(self):
        scores = np.ones((16, 16), np.float32)
        incoming = scores*1.05
        incoming[8, 7:9] = .98
        incoming[6, 7] = .4
        mask = scores > 0
        mask[5, 9] = False
        wins = coherent_winners(scores, incoming, mask)
        self.assertTrue(wins[8, 7:9].all())
        self.assertFalse(wins[6, 7] or wins[5, 9])
        colour = np.full((16, 16, 3), 110, np.uint8)
        with TemporaryDirectory() as scratch:
            tiles = DetailTiles(Path(scratch), (16, 16), np.eye(3), np.uint16)
            tiles.tile_size = 8
            tiles.compose(0, 0, colour, scores, scores > 0, 0)
            tiles.compose(0, 0, colour, incoming, mask, 1)
            for x, y in tiles.positions:
                actual = tiles.tile(x, y, 'r')['source'].copy()
                np.testing.assert_array_equal(actual, 1+wins[y:y+8, x:x+8])
