"""Tests for the Game of Life core, verified against known pattern behavior."""

import unittest

import numpy as np

from life import PATTERNS, make_board, place, simulate, step


def board_with(pattern_name: str, size: int = 20) -> np.ndarray:
    board = np.zeros((size, size), dtype=np.uint8)
    pattern = PATTERNS[pattern_name]
    place(board, pattern, 5, 5)
    return board


class StepRulesTest(unittest.TestCase):
    def test_underpopulation_dies(self):
        board = np.zeros((5, 5), dtype=np.uint8)
        board[2, 2] = 1  # lone cell, no neighbors
        self.assertEqual(step(board).sum(), 0)

    def test_birth_with_three_neighbors(self):
        board = np.zeros((5, 5), dtype=np.uint8)
        board[1, 1] = board[1, 2] = board[2, 1] = 1
        result = step(board)
        self.assertEqual(result[2, 2], 1)  # born
        self.assertEqual(result.sum(), 4)  # block forms

    def test_overpopulation_dies(self):
        board = np.zeros((5, 5), dtype=np.uint8)
        board[1:4, 1:4] = 1  # 3x3 block; center has 8 neighbors
        self.assertEqual(step(board)[2, 2], 0)


class PatternBehaviorTest(unittest.TestCase):
    def test_block_is_still_life(self):
        board = np.zeros((6, 6), dtype=np.uint8)
        board[2:4, 2:4] = 1
        np.testing.assert_array_equal(step(board), board)

    def test_blinker_oscillates_period_2(self):
        board = board_with("blinker")
        np.testing.assert_array_equal(step(step(board)), board)
        self.assertFalse(np.array_equal(step(board), board))

    def test_pulsar_oscillates_period_3(self):
        board = board_with("pulsar", size=25)
        frames = simulate(board, 3)
        np.testing.assert_array_equal(frames[3], frames[0])
        self.assertFalse(np.array_equal(frames[1], frames[0]))

    def test_glider_translates_after_4_steps(self):
        board = board_with("glider")
        moved = simulate(board, 4)[-1]
        # After 4 generations a glider is the same shape shifted (+1, +1).
        expected = np.roll(np.roll(board, 1, axis=0), 1, axis=1)
        np.testing.assert_array_equal(moved, expected)

    def test_glider_population_constant(self):
        board = board_with("glider")
        for frame in simulate(board, 12):
            self.assertEqual(frame.sum(), 5)

    def test_gun_grows_population(self):
        board = make_board(60, pattern_name="glider-gun")
        frames = simulate(board, 120)
        self.assertGreater(frames[-1].sum(), frames[0].sum())


class BoardBuildingTest(unittest.TestCase):
    def test_random_seed_reproducible(self):
        a = make_board(30, random=True, seed=7)
        b = make_board(30, random=True, seed=7)
        np.testing.assert_array_equal(a, b)

    def test_random_density(self):
        board = make_board(100, random=True, density=0.3, seed=1)
        self.assertAlmostEqual(board.mean(), 0.3, delta=0.05)

    def test_pattern_too_big_raises(self):
        with self.assertRaises(ValueError):
            make_board(5, pattern_name="pulsar")


if __name__ == "__main__":
    unittest.main()
