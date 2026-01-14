from reinforcement_leraning_dictionary import *

def main():
    
    params_list_name = "new_params_list.json"
    dynamic_table_name = "dynamic_table.json"

    NUM_SAMPLES = 6000
    lower_bound = -90
    upper_bound_list = [upper_bound for upper_bound in range(-10, -50, -2)]
    num_of_interval_list = [num for num in range(2, 31)]

    print("正在產生資料...")
    generated_data(NUM_SAMPLES, lower_bound, upper_bound_list, num_of_interval_list, params_list_name, dynamic_table_name)

    print("正在統計 loss 與 true_count...")
    loss_dict, true_dict = collect_statistics(dynamic_table_name)

    # DQN
    print("建立 Bandit 環境...")
    dqn_env = BanditEnv(loss_dict, true_dict)
    print("開始 DQN 訓練...")
    best_combo_dqn, score_dqn, dqn_rewards = train_dqn(dqn_env, visualize=False)
    with open("dqn_rewards.json", "w", encoding="utf-8") as f:
        json.dump(dqn_rewards, f, indent=4)
    print("DQN 最佳參數組合：", best_combo_dqn, "評分：", score_dqn)

    # Bandit
    print("開始 Bandit 訓練...")
    bandit_env = BanditEnv(loss_dict, true_dict)
    best_combo_bandit, score_bandit, bandit_rewards = epsilon_greedy_train(bandit_env, visualize=False)
    with open("bandit_rewards.json", "w", encoding="utf-8") as f:
        json.dump(bandit_rewards, f, indent=4)
    print("Bandit 最佳參數組合：", best_combo_bandit, "評分：", score_bandit)



if __name__ == "__main__":
    main()