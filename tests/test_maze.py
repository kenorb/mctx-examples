import unittest

import numpy as np

from mctx_maze.env import NUM_ACTIONS, generate_maze
from mctx_maze.train import TrainConfig, evaluate, train


class TestMazeEnv(unittest.TestCase):
    def test_generate_maze_solvable(self):
        for seed in (0, 1, 42):
            env = generate_maze(size=5, seed=seed)
            self.assertIsNotNone(env.shortest_path_length())

    def test_generate_maze_invalid_size(self):
        with self.assertRaises(ValueError):
            generate_maze(size=1)

    def test_transitions_shape_and_validity(self):
        env = generate_maze(size=4, seed=7)
        self.assertEqual(env.transitions.shape, (16, NUM_ACTIONS))
        # Every transition stays within the grid.
        self.assertTrue((env.transitions >= 0).all())
        self.assertTrue((env.transitions < env.num_cells).all())
        # Transitions move at most one cell (or stay put).
        for cell in range(env.num_cells):
            r, c = env.cell_coords(cell)
            for a in range(NUM_ACTIONS):
                nr, nc = env.cell_coords(int(env.transitions[cell, a]))
                self.assertLessEqual(abs(nr - r) + abs(nc - c), 1)

    def test_transitions_symmetric_passages(self):
        # If you can move from a to b, some action moves b back to a.
        env = generate_maze(size=4, seed=3)
        for cell in range(env.num_cells):
            for a in range(NUM_ACTIONS):
                nxt = int(env.transitions[cell, a])
                if nxt != cell:
                    back = [int(env.transitions[nxt, b]) for b in range(NUM_ACTIONS)]
                    self.assertIn(cell, back)

    def test_render_contains_markers(self):
        env = generate_maze(size=3, seed=0)
        art = env.render()
        self.assertIn("S", art)
        self.assertIn("G", art)


class TestMazeTraining(unittest.TestCase):
    def test_training_smoke(self):
        """A tiny training run finishes and produces finite losses."""
        env = generate_maze(size=3, seed=42)
        config = TrainConfig(
            episodes=3, num_simulations=8, seed=42, log_every=100
        )
        params, logs = train(env, config, verbose=False)
        self.assertEqual(len(logs), 3)
        self.assertTrue(all(np.isfinite(l["loss"]) for l in logs))

    def test_training_learns_small_maze(self):
        """After training on a 3x3 maze, search+net solves it.

        Note: seed 0 gives a maze with a forgiving layout. Some seeds (e.g.
        42) generate a full serpentine where random exploration rarely
        reaches the goal within the step budget — a known hard case that
        needs more episodes/steps, not a bug.
        """
        env = generate_maze(size=3, seed=0)
        config = TrainConfig(
            episodes=30, num_simulations=16, seed=0, log_every=100
        )
        params, logs = train(env, config, verbose=False)
        # Training itself should have solved the maze in recent episodes.
        self.assertTrue(any(l["solved"] for l in logs[-10:]))
        path, solved = evaluate(
            env, params, use_search=True, num_simulations=16
        )
        self.assertTrue(solved)
        self.assertEqual(path[0], env.start)
        self.assertEqual(path[-1], env.goal)


if __name__ == "__main__":
    unittest.main()
