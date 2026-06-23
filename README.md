# Reinforcement Learning for Games

Trains a Q-learning agent to play **FrozenLake**, a classic grid-world game where an agent must navigate from start to goal without falling into holes, on slippery ice.

## Problem
The agent doesn't know the rules of the game in advance. It must learn, purely through trial and error (reward = +1 for reaching the goal, 0 otherwise), the best action to take in every state.

## Why FrozenLake?
It's the standard beginner RL environment: small state space (16 states in the 4x4 grid), discrete actions (left/down/right/up), and the "slippery ice" mechanic makes it non-trivial (actions don't always do what you intend), so it's a real test of the algorithm rather than a toy.

## Algorithm: Q-Learning
1. Initialize a Q-table (states x actions) with zeros.
2. For each episode, the agent picks actions using an **epsilon-greedy policy** (explore randomly early on, exploit learned knowledge more as training progresses).
3. After each action, update the Q-table using the Q-learning update rule:
   `Q(s,a) = Q(s,a) + learning_rate * (reward + discount_factor * max(Q(s', a')) - Q(s,a))`
4. Epsilon decays over time so the agent shifts from exploration to exploitation.
5. After training, the agent is evaluated using only its learned policy (no randomness).

## How to run
```bash
pip install -r requirements.txt
python rl_frozenlake.py
```

## Results
The script prints average reward every 1000 episodes during training (you should see this trend upward) and a final success rate over 1000 test episodes. On the slippery 4x4 map, a well-trained Q-learning agent typically reaches **70-80% success rate** (note: 100% isn't realistic here because the ice is slippery — the environment has built-in randomness).

Outputs:
- `learning_progress.png` — rolling average reward over training, shows the agent improving
- `q_table.pkl` — the trained Q-table (16 states x 4 actions)
- Console output shows the learned policy as a grid of arrows (which direction the agent picks in each grid cell)

## Possible improvements (future work)
- Try `is_slippery=False` to see how much faster the agent converges in a deterministic environment
- Try the 8x8 map (`map_name="8x8"`) for a harder version
- Implement Deep Q-Learning (DQN) with a neural network instead of a table, useful for environments with large/continuous state spaces (e.g. CartPole, LunarLander)
- Compare Q-learning against SARSA (a related but different update rule)
