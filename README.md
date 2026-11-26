# Safe Cliff RL：用受限 DQN 降低學習過程中的危險行為

在可調大小、可加滑動機率的 Cliff Walking 中，比較 Q-learning、SARSA、DQN 與受限 DQN（成本網路＋自動調整的 Lagrangian λ）在**訓練期間**的掉崖次數與最終策略。

## 方法

- **DQN**：experience replay、target network，目標值採 Double DQN 形式。
- **受限 DQN**：另訓練成本網路 `Q_c` 估計未來掉崖次數，選動作依 `Q_r − λ·Q_c`；λ 依每回合是否超過掉崖預算以對偶上升自動調整（預算 0.02、上限 10）。
- 成本目標依 ε-greedy 的實際機率取期望值（on-policy），否則懸崖邊的風險會被低估。

## 結果（4×12、3 個亂數種子、各 500 回合）

| 方法 | 不滑動：訓練期間掉崖 | 不滑動：最終路線 | 滑動 0.1：最終掉崖率 |
|---|---|---|---|
| Q-learning | 137.7 ± 7.1 | 13 步 | 3.7% |
| SARSA | 78.3 ± 6.6 | 15 步 | 5.7% |
| DQN | 160.7 ± 11.4 | 13 步 | 20.7% |
| 受限 DQN | **55.0 ± 10.4** | 15 步 | **5.0%** |

![累積掉崖曲線](results/slip0/curves.png)

![最終路線與風險熱圖](results/route_risk.png)

限制：滑動環境中受限 DQN 訓練期間掉崖（144.0 ± 29.5）仍多於表格方法，且種子間差異大，是後續要改善的方向。

## 執行

```
pip install -r requirements.txt
python safe_cliff_rl.py --out results/slip0
python safe_cliff_rl.py --slip 0.1 --out results/slip01
python plot_route_risk.py
```
