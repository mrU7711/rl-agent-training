"""Grid world environment for RL training."""

import numpy as np


class GridWorld:
    """Simple grid world with obstacles and a goal."""

    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
    ACTION_NAMES = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}

    def __init__(self, grid_size=8, goal=(7, 7), obstacles=None):
        self.grid_size = grid_size
        self.goal = tuple(goal)
        self.obstacles = set(tuple(o) for o in (obstacles or []))
        self.state = (0, 0)

    def reset(self):
        self.state = (0, 0)
        return self.state

    def step(self, action):
        dx, dy = self.ACTIONS[action]
        nx, ny = self.state[0] + dx, self.state[1] + dy
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and (nx, ny) not in self.obstacles:
            self.state = (nx, ny)
        if self.state == self.goal:
            return self.state, 10.0, True
        return self.state, -0.1, False

    def get_state_dim(self):
        return 2

    def get_action_dim(self):
        return 4

    def state_to_tensor(self, state=None):
        s = state or self.state
        return np.array(s, dtype=np.float32) / self.grid_size
