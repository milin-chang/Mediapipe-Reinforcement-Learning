import json
import matplotlib.pyplot as plt

# 讀取 JSON 檔
with open("../data/dqn_rewards.json", "r", encoding="utf-8") as f:
    dqn_rewards = json.load(f)

with open("../data/bandit_rewards.json", "r", encoding="utf-8") as f:
    bandit_rewards = json.load(f)

plt.figure(figsize=(12,6))
plt.plot(dqn_rewards, label="DQN Rewards", color="blue")
plt.plot(bandit_rewards, label="Epsilon-Greedy Rewards", color="orange")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Reward per Episode: DQN vs Epsilon-Greedy")
plt.legend()
plt.grid(True)
plt.savefig("../src/visualize.png")
