"""Deep Q-Network agent."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.replay_buffer import ReplayBuffer


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, state_dim, action_dim, config):
        self.action_dim = action_dim
        self.gamma = config.get("gamma", 0.99)
        self.epsilon = config.get("epsilon_start", 1.0)
        self.epsilon_end = config.get("epsilon_end", 0.01)
        self.epsilon_decay = config.get("epsilon_decay", 0.995)
        self.batch_size = config.get("batch_size", 32)
        self.policy_net = DQN(state_dim, action_dim, config.get("hidden_dim", 128))
        self.target_net = DQN(state_dim, action_dim, config.get("hidden_dim", 128))
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.get("learning_rate", 0.001))
        self.memory = ReplayBuffer(config.get("memory_size", 10000))
        self.criterion = nn.MSELoss()

    def select_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            q = self.policy_net(torch.FloatTensor(state))
            return q.argmax().item()

    def update(self):
        if len(self.memory) < self.batch_size:
            return 0.0
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        s = torch.FloatTensor(states)
        a = torch.LongTensor(actions)
        r = torch.FloatTensor(rewards)
        ns = torch.FloatTensor(next_states)
        d = torch.FloatTensor(dones)
        q_values = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze()
        with torch.no_grad():
            next_q = self.target_net(ns).max(1)[0]
            target = r + self.gamma * next_q * (1 - d)
        loss = self.criterion(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
