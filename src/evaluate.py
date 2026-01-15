"""Agent evaluation."""

def evaluate_agent(agent, env, episodes=100, max_steps=200):
    rewards = []
    successes = 0
    for _ in range(episodes):
        state = env.reset()
        total = 0
        for _ in range(max_steps):
            s = env.state_to_tensor(state)
            action = agent.select_action(s)
            state, reward, done = env.step(action)
            total += reward
            if done:
                successes += 1
                break
        rewards.append(total)
    return {"avg_reward": sum(rewards)/len(rewards), "success_rate": successes/episodes}
