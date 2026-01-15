"""RL training pipeline."""

import yaml
from src.environment import GridWorld
from src.dqn_agent import DQNAgent


def train(config_path="config/config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    env_cfg = config["environment"]
    env = GridWorld(env_cfg["grid_size"], env_cfg["goal"], env_cfg.get("obstacles", []))
    agent = DQNAgent(env.get_state_dim(), env.get_action_dim(), config["agent"])
    rewards_history = []
    for ep in range(config["training"]["episodes"]):
        state = env.reset()
        total_reward = 0
        for _ in range(config["training"]["max_steps"]):
            s = env.state_to_tensor(state)
            action = agent.select_action(s)
            next_state, reward, done = env.step(action)
            ns = env.state_to_tensor(next_state)
            agent.memory.push(s, action, reward, ns, done)
            agent.update()
            state = next_state
            total_reward += reward
            if done:
                break
        rewards_history.append(total_reward)
        if (ep + 1) % config["agent"].get("target_update", 10) == 0:
            agent.update_target()
        if (ep + 1) % 100 == 0:
            avg = sum(rewards_history[-100:]) / min(100, len(rewards_history))
            print(f"Episode {ep+1}: avg_reward={avg:.2f}, epsilon={agent.epsilon:.3f}")
    return rewards_history


if __name__ == "__main__":
    train()
