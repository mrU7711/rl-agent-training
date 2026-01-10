# RL Agent Training

Reinforcement learning agent training using Deep Q-Network (DQN) and Q-Learning for grid world navigation.

## Project Structure

```
rl-agent-training/
├── src/
│   ├── environment.py       # Grid world environment
│   ├── q_learning.py        # Tabular Q-Learning agent
│   ├── dqn_agent.py         # Deep Q-Network agent
│   ├── replay_buffer.py     # Experience replay buffer
│   ├── train.py             # Training loop
│   ├── evaluate.py          # Agent evaluation
│   └── visualize.py         # Training visualization
├── tests/
│   ├── test_environment.py
│   └── test_agent.py
├── config/config.yaml
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/rl-agent-training.git
cd rl-agent-training
pip install -r requirements.txt
```

## Usage

```bash
python -m src.train --config config/config.yaml
```

## Algorithms

- **Q-Learning**: Tabular method for small state spaces
- **DQN**: Neural network function approximation with experience replay

## License

MIT License
