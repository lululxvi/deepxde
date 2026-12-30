"""Regression tests for NumPy geometry normals; run on an installed DeepXDE."""
import unittest
import numpy as np
from deepxde.geometry.geometry_2d import Disk
from deepxde.geometry.geometry_nd import Hypersphere
from deepxde.geometry.csg import CSGDifference, CSGIntersection


class BoundaryNormalsTest(unittest.TestCase):
    def check_normals(self, shape, points, expected):
        with np.errstate(divide="raise", invalid="raise"):
            actual = shape.boundary_normal(np.asarray(points, dtype=np.float32))
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
        self.assertTrue(np.isfinite(actual).all())

    def test_disk_center_in_mixed_batch(self):
        self.check_normals(Disk([2, -1], 2),
                           [[2, -1], [4, -1], [2, -3], [3, -1], [5, -1]],
                           [[0, 0], [1, 0], [0, -1], [0, 0], [0, 0]])

    def test_hypersphere_center_in_mixed_batch(self):
        self.check_normals(Hypersphere([1, 2, 3], 2),
                           [[1, 2, 3], [1, 4, 3], [1, 2, 1], [1, 2, 4]],
                           [[0, 0, 0], [0, 1, 0], [0, 0, -1], [0, 0, 0]])

    def test_intersection_boundary_at_other_center(self):
        for cls, dimension in [(Disk, 2), (Hypersphere, 3)]:
            with self.subTest(dimension=dimension):
                center = np.zeros(dimension)
                offset = center.copy()
                offset[0] = 1
                a, b = cls(center, 2), cls(offset, 1)
                shape = CSGIntersection(a, b)
                point = center[None, :]
                self.assertTrue(shape.on_boundary(point)[0])
                self.check_normals(shape, point, -offset[None, :])

    def test_difference_boundary_at_outer_center(self):
        for cls, dimension in [(Disk, 2), (Hypersphere, 3)]:
            with self.subTest(dimension=dimension):
                center = np.zeros(dimension)
                offset = center.copy()
                offset[0] = 1
                shape = CSGDifference(cls(center, 3), cls(offset, 1))
                point = center[None, :]
                self.assertTrue(shape.on_boundary(point)[0])
                self.check_normals(shape, point, offset[None, :])

    def test_ordinary_boundary_and_empty_batch(self):
        for cls, dimension in [(Disk, 2), (Hypersphere, 3)]:
            with self.subTest(dimension=dimension):
                center = np.zeros(dimension)
                direction = np.ones(dimension) / np.sqrt(dimension)
                shape = cls(center, 2)
                self.check_normals(shape, [2 * direction], [direction])
                self.check_normals(shape, np.empty((0, dimension)),
                                   np.empty((0, dimension)))

if __name__ == "__main__":
    unittest.main()
