import json
import numpy as np
from collections import defaultdict, deque
import gym
from gym import spaces
import torch
import torch.nn as nn
import torch.optim as optim
import random
import matplotlib.pyplot as plt
from reinforcement_leraning_dictionary import *
from tree_poss_dictionary import YogaDetectFunctionClass, InteravalFunctionClass

def generated_data(NUM_SAMPLES, lower_bound, upper_bound_list, num_of_interval_list, params_list_name, dynamic_table_name):
    Dynamic_Table = []
    pose_type = 'left_angle'
    pose_describe = 'tree_pose_left_hands_up'

    landmark_keys = [
        "left_wrist", "left_shoulder", "right_wrist", "right_shoulder",
        "left_ankle", "right_knee", "right_ankle", "left_knee",
        "left_hip", "right_hip"
    ]

    initial_params = {key: YogaDetectFunctionClass.random_landmark() for key in landmark_keys}
    YogaDetectFunction = YogaDetectFunctionClass(**initial_params)
    InteravalFunction = InteravalFunctionClass()

    new_params_list = [
        {key: YogaDetectFunctionClass.random_landmark() for key in landmark_keys}
        for _ in range(NUM_SAMPLES)
    ]

    for _num_samle_index in range(NUM_SAMPLES):
        _combination_result = []

        for upper_bound in upper_bound_list:
            for num_of_interval in num_of_interval_list:
                tree_pose_angle_value, tree_pose_distance_value = YogaDetectFunction.calculate_tree_pose()
                _interval = InteravalFunction.computing_interval(
                    pose_type, pose_describe, upper_bound, lower_bound, num_of_interval
                )
                information_dictionary = InteravalFunction.computing_single_location_value(
                    pose_type, pose_describe, _interval, tree_pose_angle_value['left_elbow_angle']
                )

                if information_dictionary['boolen']['location_boolen_value']:
                    true_indices = [i for i, v in enumerate(information_dictionary['array']['test_angle_location']) if v][0]
                    _result = {
                        'upper_bound': upper_bound,
                        'num_of_interval': num_of_interval,
                        'location_boolen': information_dictionary['boolen']['location_boolen_value'],
                        'loss_value': information_dictionary['array']['loss_value'][true_indices],
                        'true_indices': true_indices
                    }
                else:
                    _result = {
                        'upper_bound': upper_bound,
                        'num_of_interval': num_of_interval,
                        'location_boolen': information_dictionary['boolen']['location_boolen_value'],
                        'loss_value': None,
                        'true_indices': None
                    }

                _combination_result.append(_result)

        Dynamic_Table.append({
            "params_list_index": _num_samle_index,
            "result": _combination_result
        })

        new_params = new_params_list[_num_samle_index]
        YogaDetectFunction.update_landmarks(new_params)

    serializable_params_list = YogaDetectFunction.serialize_new_params_list(new_params_list)

    with open(params_list_name, "w", encoding="utf-8") as f:
        json.dump(serializable_params_list, f, indent=4, ensure_ascii=False)

    with open(dynamic_table_name, "w", encoding="utf-8") as f:
        json.dump(Dynamic_Table, f, indent=4, ensure_ascii=False)


def collect_statistics(dynamic_table_name):
    with open(dynamic_table_name, "r", encoding="utf-8") as f:
        Dynamic_Table = json.load(f)

    combo_loss_stats = defaultdict(float)
    combo_true_stats = defaultdict(int)

    for entry in Dynamic_Table:
        for res in entry["result"]:
            num = res["num_of_interval"]
            upper = res["upper_bound"]
            loss = res["loss_value"]
            loc = res["location_boolen"]

            if loss is None:
                loss = 0

            key = (num, upper)
            combo_loss_stats[key] += loss
            if loc:
                combo_true_stats[key] += 1

    return dict(combo_loss_stats), dict(combo_true_stats)



class BanditEnv(gym.Env):
    def __init__(self, loss_dict, true_dict):
        super(BanditEnv, self).__init__()
        self.arms = list(loss_dict.keys())
        self.loss_dict = loss_dict
        self.true_dict = true_dict
        self.action_space = spaces.Discrete(len(self.arms))
        self.observation_space = spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32)

        self.L_min, self.L_max = 0, max(loss_dict.values())
        self.T_min, self.T_max = 0, max(true_dict.values())

    def reset(self):
        return np.array([0.0], dtype=np.float32)

    def compute_reward(self, loss, true_count):
        L_norm = 1 - (loss - self.L_min) / (self.L_max - self.L_min + 1e-8)
        T_norm = (true_count - self.T_min) / (self.T_max - self.T_min + 1e-8)
        α = 0.5
        return α * T_norm + (1 - α) * L_norm

    def step(self, action):
        num, upper = self.arms[action]
        loss = self.loss_dict[(num, upper)]
        true_count = self.true_dict[(num, upper)]
        reward = self.compute_reward(loss, true_count)
        return np.array([0.0], dtype=np.float32), reward, False, {}


def epsilon_greedy_train(env, episodes=2000, epsilon=0.1, visualize=True):
    Q = np.zeros(env.action_space.n)
    counts = np.zeros(env.action_space.n)
    rewards_list = []

    for ep in range(episodes):
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q)
        _, reward, _, _ = env.step(action)
        counts[action] += 1
        lr = 1 / counts[action]
        Q[action] += lr * (reward - Q[action])
        rewards_list.append(reward)

    if visualize:
        plt.plot(rewards_list)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Bandit Reward over Episodes")
        plt.show()

    best_action = np.argmax(Q)
    best_reward = Q[best_action]
    return env.arms[best_action], best_reward, rewards_list



class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)


def train_dqn(env, episodes=2000, gamma=0.99, epsilon=0.1, lr=1e-3, batch_size=32, visualize=True):
    n_actions = env.action_space.n
    policy_net = DQN(env.observation_space.shape[0], n_actions)
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    criterion = nn.MSELoss()
    memory = deque(maxlen=10000)
    rewards_list = []

    for ep in range(episodes):
        obs = env.reset()  # 每個 episode 重置
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = policy_net(torch.FloatTensor(obs))
                action = torch.argmax(q_values).item()

        next_obs, reward, done, _ = env.step(action)
        memory.append((obs, action, reward, next_obs))
        rewards_list.append(reward)

        if len(memory) >= batch_size:
            batch_idx = np.random.choice(len(memory), batch_size, replace=False)
            batch_samples = [memory[idx] for idx in batch_idx]
            obs_batch = torch.FloatTensor([s[0] for s in batch_samples])
            action_batch = torch.LongTensor([s[1] for s in batch_samples]).unsqueeze(1)
            reward_batch = torch.FloatTensor([s[2] for s in batch_samples])
            q_values = policy_net(obs_batch).gather(1, action_batch).squeeze()
            loss = criterion(q_values, reward_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    if visualize:
        plt.plot(rewards_list)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("DQN Reward over Episodes")
        plt.show()

    best_action = np.argmax(policy_net(torch.FloatTensor(env.reset())).detach().numpy())
    best_reward = rewards_list[best_action] if best_action < len(rewards_list) else max(rewards_list)
    return env.arms[best_action], best_reward, rewards_list

