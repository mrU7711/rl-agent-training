"""Tests for grid world."""

import pytest
from src.environment import GridWorld


class TestGridWorld:
    def test_reset(self):
        env = GridWorld()
        state = env.reset()
        assert state == (0, 0)

    def test_step(self):
        env = GridWorld()
        env.reset()
        state, reward, done = env.step(1)  # DOWN
        assert state == (1, 0)
        assert not done

    def test_goal(self):
        env = GridWorld(grid_size=2, goal=(1, 1))
        env.reset()
        env.step(1)  # DOWN
        _, reward, done = env.step(3)  # RIGHT
        assert done
        assert reward == 10.0

    def test_obstacle(self):
        env = GridWorld(grid_size=4, obstacles=[(1, 0)])
        env.reset()
        state, _, _ = env.step(1)  # try to move to obstacle
        assert state == (0, 0)  # should stay
