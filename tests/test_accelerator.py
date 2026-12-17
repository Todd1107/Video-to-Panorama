"""The optional GPU backend must preserve matching order and coverage."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from conversion import accelerator as gpu
from conversion.rendering.road_coverage import _compare
from conversion.rendering.road_raster import native_samples, image_pyramid


class TestFallback(unittest.TestCase):
    def tearDown(self):
        gpu.configure('cpu')

    def test_cpu_never_probes_cuda(self):
        with patch.object(gpu, 'Cuda', side_effect=AssertionError) as probe:
            gpu.configure('cpu')
            probe.assert_not_called()
            self.assertIsNone(gpu.dispatch('match'))

    def test_missing_dependency_or_driver(self):
        for error in (ImportError(), RuntimeError(), OSError()):
            with patch.object(gpu, 'Cuda', side_effect=error):
                gpu.configure('auto')
                self.assertEqual(gpu.status()['active'], 'cpu')
                self.assertIsNone(gpu.dispatch('compare'))

    def test_runtime_failure_retries_without_device(self):
        image = np.zeros((100, 110), np.uint8)
        args = image.astype(np.float32), image == 0, image, np.ones(image.shape, 'f'), np.eye(3), (110, 100)
        gpu.configure('cpu')
        expected = _compare(*args)
        with patch.object(gpu, 'Cuda') as constructor:
            constructor.return_value.compare.side_effect = MemoryError()
            gpu.configure('auto')
            for _ in range(2):
                np.testing.assert_array_equal(_compare(*args), expected)
            self.assertEqual(constructor.return_value.compare.call_count, 1)
            self.assertEqual(gpu.status()['active'], 'cpu')


class TestDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gpu.configure('auto')
        if gpu._backend is None:
            raise unittest.SkipTest('CUDA unavailable')

    @classmethod
    def tearDownClass(cls):
        gpu.configure('cpu')

    def test_sift_ties_and_non_integral_input(self):
        rng = np.random.default_rng(23)
        a, b = rng.integers(0, 256, (2, 300, 128)).astype('f')
        b[:2] = a[0]
        ids = gpu.dispatch('match', a, b)
        self.assertIsNotNone(ids)
        cpu = cv.BFMatcher().knnMatch(a, b, k=2)
        np.testing.assert_array_equal(ids[:, 0], [m.trainIdx for m, n in cpu])
        np.testing.assert_array_equal(np.sqrt(ids[:, 1:].astype('f')), [[m.distance, n.distance] for m,n in cpu])
        a[0, 0] = .25
        self.assertIsNone(gpu.dispatch('match', a, b))

    def test_overlap_and_inverse_projection(self):
        rng = np.random.default_rng(72)
        h, w = 120, 160
        image = rng.integers(0, 256, (h, w), dtype=np.uint8)
        mask = np.ones((h, w), bool)
        mask[:10, :60] = False
        mask[50:70, 75:100] = False
        transform = np.array([[1.02, .04, 1.7], [-.02, .99, 3.5], [.0003, .0001, 1.]])
        y, x = np.indices((h, w), dtype='f')
        pyramid = image_pyramid(rng.integers(0, 256, (2*h, 2*w, 3), dtype=np.uint8))
        def evaluate():
            overlap = _compare(image.astype('f'), mask, image, mask.astype('f'), transform, (w,h))
            return (*overlap, *native_samples(pyramid, (x*2,y*2), mask.astype('uint8'), transform, (w,h)))
        result = evaluate()
        self.assertEqual(gpu.status()['active'], 'cuda')
        with patch.object(gpu, '_backend', None):
            reference = evaluate()
        for a, b in zip(result[:-1], reference[:-1]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(result[-1][result[-2]], reference[-1][reference[-2]])
