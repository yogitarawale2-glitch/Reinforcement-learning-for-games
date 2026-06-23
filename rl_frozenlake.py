"""
Reinforcement Learning for Games
-----------------------------------
Trains a Q-learning agent to solve the FrozenLake game using Gymnasium
(the maintained successor to OpenAI Gym).

Game: FrozenLake-v1
The agent starts at "S", must reach the goal "G" without falling into
a hole "H", walking on frozen tiles "F". Slippery ice makes movement
probabilistic, which makes this a genuinely interesting RL problem.

How to use:
Run: python rl_frozenlake.py
"""

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import pickle

# ----------------------------
# 1. Setup environment
# ----------------------------
env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)

state_size = env.observation_space.n
action_size = env.action_space.n
print(f"States: {state_size}, Actions: {action_size}")

# ----------------------------
# 2. Q-learning hyperparameters
# ----------------------------
EPISODES = 15000
LEARNING_RATE = 0.8
DISCOUNT_FACTOR = 0.95
MAX_EPSILON = 1.0
MIN_EPSILON = 0.01
EPSILON_DECAY = 0.0005

# ----------------------------
# 3. Initialize Q-table
# ----------------------------
q_table = np.zeros((state_size, action_size))

rewards_per_episode = []
epsilon = MAX_EPSILON

# ----------------------------
# 4. Training loop
# ----------------------------
print("\nTraining agent...")
for episode in range(EPISODES):
    state, info = env.reset()
    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):
        # Epsilon-greedy action selection
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()  # explore
        else:
            action = np.argmax(q_table[state, :])  # exploit

        new_state, reward, terminated, truncated, info = env.step(action)

        # Q-learning update rule
        q_table[state, action] = q_table[state, action] + LEARNING_RATE * (
            reward + DISCOUNT_FACTOR * np.max(q_table[new_state, :]) - q_table[state, action]
        )

        state = new_state
        total_reward += reward

    # Decay epsilon (explore less over time as agent learns)
    epsilon = max(MIN_EPSILON, epsilon - EPSILON_DECAY)
    rewards_per_episode.append(total_reward)

    if (episode + 1) % 1000 == 0:
        avg_reward = np.mean(rewards_per_episode[-1000:])
        print(f"Episode {episode + 1}/{EPISODES} - Avg reward (last 1000): {avg_reward:.3f} "
              f"- Epsilon: {epsilon:.3f}")

env.close()
print("\nTraining complete!")

# ----------------------------
# 5. Plot learning progress
# ----------------------------
# Rolling average reward to show learning trend
window = 100
rolling_avg = [np.mean(rewards_per_episode[max(0, i - window):i + 1])
                for i in range(len(rewards_per_episode))]

plt.figure(figsize=(10, 5))
plt.plot(rolling_avg)
plt.title(f"Learning Progress (Rolling Average over {window} episodes)")
plt.xlabel("Episode")
plt.ylabel("Average Reward (Success Rate)")
plt.tight_layout()
plt.savefig("learning_progress.png")
plt.close()
print("Saved learning_progress.png")

# ----------------------------
# 6. Visualize learned Q-table as policy
# ----------------------------
action_arrows = {0: "<", 1: "v", 2: ">", 3: "^"}  # Left, Down, Right, Up
policy = np.array([action_arrows[np.argmax(q_table[s])] for s in range(state_size)])
policy_grid = policy.reshape(4, 4)
print("\nLearned policy (best action per state):")
for row in policy_grid:
    print(" ".join(row))

# ----------------------------
# 7. Evaluate trained agent (no exploration, pure exploitation)
# ----------------------------
print("\nEvaluating trained agent over 1000 test episodes...")
env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
test_episodes = 1000
successes = 0

for _ in range(test_episodes):
    state, info = env.reset()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = np.argmax(q_table[state, :])
        state, reward, terminated, truncated, info = env.step(action)
        if reward == 1:
            successes += 1
env.close()

success_rate = successes / test_episodes * 100
print(f"Success rate after training: {success_rate:.1f}% ({successes}/{test_episodes})")

# ----------------------------
# 8. Save Q-table
# ----------------------------
with open("q_table.pkl", "wb") as f:
    pickle.dump(q_table, f)
print("\nSaved trained Q-table to q_table.pkl")
