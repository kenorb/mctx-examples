import unittest

import numpy as np

from mctx_tsp.search import solve_tsp
from mctx_tsp.tsp import (
    distance_matrix,
    make_cities,
    nearest_neighbor_tour,
    optimal_tour,
    tour_length,
)


class TestTspBaselines(unittest.TestCase):
    def test_make_cities_shape_and_bounds(self):
        cities = make_cities(6, seed=1)
        self.assertEqual(cities.shape, (6, 2))
        self.assertTrue((cities >= 0).all() and (cities <= 1).all())

    def test_make_cities_too_few(self):
        with self.assertRaises(ValueError):
            make_cities(2)

    def test_distance_matrix_symmetric_zero_diag(self):
        dist = distance_matrix(make_cities(5, seed=2))
        self.assertTrue(np.allclose(dist, dist.T))
        self.assertTrue(np.allclose(np.diag(dist), 0.0))

    def test_nearest_neighbor_valid_tour(self):
        dist = distance_matrix(make_cities(7, seed=3))
        tour = nearest_neighbor_tour(dist)
        self.assertEqual(sorted(tour), list(range(7)))

    def test_optimal_tour_beats_or_matches_nn(self):
        dist = distance_matrix(make_cities(7, seed=4))
        best = optimal_tour(dist)
        assert best is not None
        nn = nearest_neighbor_tour(dist)
        self.assertLessEqual(tour_length(best, dist), tour_length(nn, dist))

    def test_optimal_tour_none_for_large(self):
        dist = distance_matrix(make_cities(12, seed=5))
        self.assertIsNone(optimal_tour(dist, max_cities=10))


class TestTspSearch(unittest.TestCase):
    def test_solve_produces_valid_tour(self):
        dist = distance_matrix(make_cities(6, seed=42))
        result = solve_tsp(dist, num_simulations=64, seed=42)
        self.assertEqual(sorted(result.tour), list(range(6)))
        self.assertEqual(result.tour[0], 0)
        self.assertAlmostEqual(
            result.length, tour_length(result.tour, dist), places=5
        )
        self.assertIsNotNone(result.first_step_tree)

    def test_solve_close_to_optimal(self):
        dist = distance_matrix(make_cities(7, seed=42))
        result = solve_tsp(dist, num_simulations=256, seed=42)
        best = optimal_tour(dist)
        assert best is not None
        best_len = tour_length(best, dist)
        # MCTS should be within 25% of the optimum on a small instance.
        self.assertLessEqual(result.length, best_len * 1.25)

    def test_too_many_cities_raises(self):
        dist = np.ones((32, 32))
        with self.assertRaises(ValueError):
            solve_tsp(dist)


if __name__ == "__main__":
    unittest.main()
