"""Tests for DQN agent."""

import pytest
import numpy as np
from src.dqn_agent import DQNAgent, DQN
import torch


class TestDQN:
    def test_output_shape(self):
        net = DQN(2, 4)
        x = torch.randn(1, 2)
        out = net(x)
        assert out.shape == (1, 4)


class TestDQNAgent:
    def test_select_action(self):
        agent = DQNAgent(2, 4, {"epsilon_start": 0.0})
        action = agent.select_action(np.array([0.5, 0.5]))
        assert 0 <= action < 4

    def test_memory(self):
        agent = DQNAgent(2, 4, {})
        agent.memory.push([0, 0], 1, 0.5, [0, 1], False)
        assert len(agent.memory) == 1
