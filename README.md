Safe Cliff RL：用受限 DQN 降低學習過程中的危險行為

在可調大小、可加滑動機率的 Cliff Walking 中，比較 Q-learning、SARSA、DQN 與受限 DQN（成本網路＋自動調整的 Lagrangian λ）在訓練期間的掉崖次數與最終策略。

執行：pip install -r requirements.txt，再執行 python safe_cliff_rl.py --slip 0.1 --out results/slip01；最終路線與風險熱圖：python plot_route_risk.py。