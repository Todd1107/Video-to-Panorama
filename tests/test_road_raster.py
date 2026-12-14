"""Check that edge enhancement respects source colours and support."""
import unittest

import cv2 as cv
import numpy as np

from conversion.rendering.road_raster import bounded_cubic


class TestRaster(unittest.TestCase):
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
        self.assertFalse(delta[11, 11:14].any())
        self.assertGreater(delta[valid].max(), 0)
        self.assertLessEqual(delta[valid].max(), 4)
        self.assertTrue((samples[valid] >= neighbours.min(0)[valid]).all())
        self.assertTrue((samples[valid] <= neighbours.max(0)[valid]).all())
