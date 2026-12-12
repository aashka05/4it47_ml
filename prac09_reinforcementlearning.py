import numpy as np
import gymnasium as gym
import random

# Create FrozenLake environment
env = gym.make("FrozenLake-v1", is_slippery=False)
# Get number of states and actions
state_size = env.observation_space.n
action_size = env.action_space.n
print("Number of States:", state_size)
print("Number of Actions:", action_size)

# Initialize Q-table
q_table = np.zeros((state_size, action_size))
# Hyperparameters
learning_rate = 0.8
discount_factor = 0.95
epsilon = 1.0
epsilon_decay = 0.001
min_epsilon = 0.01
episodes = 10000
print("Initial Q-Table:")
print(q_table)

# Training
for episode in range(episodes):
    state, info = env.reset()
    done = False
    while not done:
        # Epsilon-greedy action selection
        if random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])
        # Take action
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        # Update Q-table
        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])
        new_value = old_value + learning_rate * (
            reward + discount_factor * next_max - old_value
        )
        q_table[state, action] = new_value
        state = next_state
    # Reduce exploration rate
    epsilon = max(min_epsilon, epsilon - epsilon_decay)
print("Training Completed!")
print("\nTrained Q-Table:")
print(q_table)

total_rewards = 0
test_episodes = 100

for episode in range(test_episodes):
    state, info = env.reset()
    done = False
    while not done:
        # Select best action
        action = np.argmax(q_table[state])
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_rewards += reward
# Calculate success rate
success_rate = (total_rewards / test_episodes) * 100
print("Total Rewards:", total_rewards)
print("Success Rate:", success_rate, "%")

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(8, 5))
sns.heatmap(
    q_table,
    annot=True,
    cmap="YlGnBu",
    fmt=".2f"
)
plt.xlabel("Actions (0: Left, 1: Down, 2: Right, 3: Up)")
plt.ylabel("States")
plt.title("Trained Q-Table")
plt.show()