"""Tabular Q-Learning agent."""

import numpy as np


class QLearningAgent:
    def __init__(self, state_space, action_space, lr=0.1, gamma=0.99, epsilon=0.1):
        self.q_table = np.zeros((state_space, state_space, action_space))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.action_space = action_space

    def select_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_space)
        return np.argmax(self.q_table[state[0], state[1]])

    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[state[0], state[1], action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state[0], next_state[1]])
        self.q_table[state[0], state[1], action] += self.lr * (target - current_q)
