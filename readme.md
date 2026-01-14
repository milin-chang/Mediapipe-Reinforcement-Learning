# Mediapipe-Reinforcement-Learning
這個專案是可以針對 Mediapipe 的姿勢辨識，模擬資料，並訓練不同的 Reinforcement-Learning 模型的表現，藉此來訓練哪一種辨識角度最適合使用者。優化目標結合 Set Cover Problem ，來約束 Loss Value 的下界，避免 Overrating。


## 優化目標
強化式學習優化目標，是在多組參數組合（如區間數與角度上限）中，找出同時兼顧「姿勢判定成功率」與「姿勢誤差最小化」的最佳策略。系統將成功命中的次數（true count）與累積的 loss value 進行正規化，並加權組合成 reward。透過最大化 reward，模型學習選擇能提升判斷穩定度、降低姿勢偏差的參數設定，達成整體表現最佳化。

## Loss Value 
Loss Value 主要來自姿勢角度與目標區間的偏差計算。首先，系統會依據 upper_bound、lower_bound 與 num_of_interval 將角度範圍切分為多個區間。接著，比較實際量測到的關節角度（如 left_elbow_angle）落在哪一個區間，並計算其與該區間中心或邊界的距離差。此差值即為 loss_value，代表姿勢偏離理想位置的程度；數值越小表示姿勢越接近正確。

## 支援模型
- <code> DQN</code>: Deep Q-Network
- <code> EG </CODE>: Epsilon-Greedy Bandit


## Q-Value 比較圖
<image src="src/visualize.png">









