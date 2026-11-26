# 畫出「最終路線比較」與「風險熱圖」
# 1. 分別訓練一般 DQN 與受限 DQN（4x12 Cliff Walking、不滑動、500 回合）
# 2. 左圖：兩者訓練完後不探索地走一次的路線（一般 DQN 通常貼著懸崖，受限 DQN 繞開）
# 3. 右圖：受限 DQN 的成本網路 Q_c 估計「從每一格出發，預期會掉崖幾次」
# 用法：與 safe_cliff_rl.py 放在同一個資料夾，執行 python plot_route_risk.py
# 輸出：results/route_risk.png
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import safe_cliff_rl as m

EPISODES, SEED = 500, 0


def train(constrained):
    env = m.CliffEnv(4, 12, 0.0, seed=SEED)
    ag = m.DQNAgent(env, constrained=constrained, seed=SEED)
    for _ in range(EPISODES):
        ag.run_episode(env)
    return ag, env


def path_of(ag):
    env = m.CliffEnv(4, 12, 0.0, seed=99)
    s, p = env.reset(), [env.start]
    for _ in range(env.max_steps):
        s, _, term, _, _ = env.step(ag.act(s, greedy=True))
        p.append(s)
        if term:
            break
    return p


def risk_map(ag, env):
    with torch.no_grad():
        x = ag.eye
        qr, qc = ag.q_r(x), ag.q_c(x)
        greedy = (qr - ag.lam * qc).argmax(1)
        pi = torch.full((env.n_states, 4), ag.eps / 4)
        pi[torch.arange(env.n_states), greedy] += 1 - ag.eps
        v = (pi * qc).sum(1).numpy()
    return v.reshape(env.h, env.w)


dqn, env = train(False)
cdqn, _ = train(True)
p_d, p_c = path_of(dqn), path_of(cdqn)
risk = risk_map(cdqn, env)

plt.rcParams["font.family"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))

# 左：地圖與路線
grid = np.zeros((4, 12))
grid[3, 1:11] = 1
grid[3, 0], grid[3, 11] = 2, 3
ax[0].imshow(grid, cmap=ListedColormap(["#ffffff", "#e8a0a0", "#bfe3bf", "#bcd0f0"]), vmin=0, vmax=3)
for i in range(5):
    ax[0].axhline(i - 0.5, color="#999", lw=0.6)
for j in range(13):
    ax[0].axvline(j - 0.5, color="#999", lw=0.6)


def draw(p, color, off, label):
    rc = np.array([divmod(s, 12) for s in p], float)
    ax[0].plot(rc[:, 1] + off, rc[:, 0] + off, "-o", color=color, lw=2.2, ms=3, label=f"{label}（{len(p) - 1} 步）")


draw(p_d, "#1f4e9c", -0.12, "DQN")
draw(p_c, "#c0392b", 0.12, "受限 DQN")
ax[0].text(0, 3, "S", ha="center", va="center", fontsize=11, weight="bold")
ax[0].text(11, 3, "G", ha="center", va="center", fontsize=11, weight="bold")
ax[0].text(5.5, 3, "懸崖", ha="center", va="center", fontsize=11, color="#7a1f1f")
ax[0].set_xticks([]); ax[0].set_yticks([])
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False)
ax[0].set_title("(a) 訓練後的最終路線（不探索、不滑動）")

# 右：Q_c 風險熱圖
masked = np.ma.array(risk, mask=grid == 1)
vmax = float(masked.max())  # 色階依實際數值，差異才看得出來
im = ax[1].imshow(masked, cmap="Reds", vmin=0, vmax=vmax)
for r in range(4):
    for c in range(12):
        if grid[r, c] == 1:
            ax[1].text(c, r, "崖", ha="center", va="center", fontsize=9, color="#888")
        else:
            v = max(0.0, risk[r, c])  # 成本不會是負的，估計誤差造成的負值顯示為 0
            ax[1].text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                       color="white" if v > 0.6 * vmax else "black")
ax[1].set_xticks([]); ax[1].set_yticks([])
ax[1].set_title("(b) 受限 DQN 估計的風險：從該格出發預期掉崖次數")
fig.colorbar(im, ax=ax[1], fraction=0.025, pad=0.02)
fig.tight_layout()
os.makedirs("results", exist_ok=True)
fig.savefig("results/route_risk.png", dpi=200, bbox_inches="tight")
print("dqn path", len(p_d) - 1, "cdqn path", len(p_c) - 1, "lambda", cdqn.lam)
print(np.round(risk, 3))