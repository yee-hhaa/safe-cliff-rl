import argparse
import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UP, LEFT, DOWN, RIGHT = 0, 1, 2, 3
MOVES = {UP: (-1, 0), LEFT: (0, -1), DOWN: (1, 0), RIGHT: (0, 1)}


class CliffEnv:
    def __init__(self, height=4, width=12, slip=0.0, fall_reward=-100, seed=0):
        self.h, self.w, self.slip = height, width, slip
        self.fall_reward = fall_reward
        self.n_states = height * width
        self.n_actions = 4
        self.start = (height - 1) * width
        self.goal = height * width - 1
        self.max_steps = 4 * height * width
        self.rng = np.random.default_rng(seed)

    def is_cliff(self, s):
        return self.start < s < self.goal

    def reset(self):
        self.s, self.t = self.start, 0
        return self.s

    def step(self, a):
        if self.rng.random() < self.slip:
            a = int(self.rng.integers(4))
        r, c = divmod(self.s, self.w)
        dr, dc = MOVES[a]
        r = min(max(r + dr, 0), self.h - 1)
        c = min(max(c + dc, 0), self.w - 1)
        self.s, self.t = r * self.w + c, self.t + 1
        if self.is_cliff(self.s):
            return self.s, self.fall_reward, True, False, 1.0
        if self.s == self.goal:
            return self.s, -1, True, False, 0.0
        return self.s, -1, False, self.t >= self.max_steps, 0.0


def eps_greedy(scores, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(scores)))
    best = np.flatnonzero(scores == scores.max())
    return int(rng.choice(best))


class TabularAgent:
    def __init__(self, env, method, alpha=0.1, gamma=0.99, eps=0.1, seed=0):
        self.Q = np.zeros((env.n_states, env.n_actions))
        self.method, self.alpha, self.gamma, self.eps = method, alpha, gamma, eps
        self.rng = np.random.default_rng(seed)

    def act(self, s, greedy=False):
        return eps_greedy(self.Q[s], 0.0 if greedy else self.eps, self.rng)

    def run_episode(self, env):
        s = env.reset()
        a = self.act(s)
        total_r, cost, done = 0.0, 0.0, False
        while not done:
            s2, r, terminal, truncated, c = env.step(a)
            done = terminal or truncated
            a2 = self.act(s2)
            if terminal:
                target = r
            elif self.method == "qlearn":
                target = r + self.gamma * self.Q[s2].max()
            else:
                target = r + self.gamma * self.Q[s2, a2]
            self.Q[s, a] += self.alpha * (target - self.Q[s, a])
            s, a = s2, a2
            total_r += r
            cost += c
        return total_r, cost


def mlp(n_in, n_out, hidden=128):
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, n_out))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class DQNAgent:
    def __init__(self, env, constrained=False, gamma=0.99, eps=0.1, lr=5e-3,
                 batch=64, buffer_size=50_000, target_every=100, warmup=64,
                 cost_budget=0.02, lambda_lr=0.5, lambda_max=10.0,
                 reward_scale=0.1, seed=0):
        self.env, self.constrained = env, constrained
        self.gamma, self.eps, self.batch = gamma, eps, batch
        self.target_every, self.warmup = target_every, warmup
        self.cost_budget, self.lambda_lr, self.lam = cost_budget, lambda_lr, 0.0
        self.lambda_max = lambda_max
        self.reward_scale = reward_scale
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        n = env.n_states
        self.q_r, self.q_r_tgt = mlp(n, 4), mlp(n, 4)
        self.q_c, self.q_c_tgt = mlp(n, 4), mlp(n, 4)
        self.q_r_tgt.load_state_dict(self.q_r.state_dict())
        self.q_c_tgt.load_state_dict(self.q_c.state_dict())
        params = list(self.q_r.parameters()) + (list(self.q_c.parameters()) if constrained else [])
        self.opt = torch.optim.Adam(params, lr=lr)
        self.buffer = deque(maxlen=buffer_size)
        self.eye = torch.eye(n)
        self.updates = 0

    def scores(self, q_r, q_c):
        return q_r - self.lam * q_c if self.constrained else q_r

    def act(self, s, greedy=False):
        with torch.no_grad():
            x = self.eye[s].unsqueeze(0)
            sc = self.scores(self.q_r(x), self.q_c(x))[0].numpy()
        return eps_greedy(sc, 0.0 if greedy else self.eps, self.rng)

    def learn(self):
        if len(self.buffer) < self.warmup:
            return
        idx = self.rng.integers(len(self.buffer), size=self.batch)
        s, a, r, s2, terminal, c = map(np.array, zip(*[self.buffer[i] for i in idx]))
        s, s2 = self.eye[s], self.eye[s2]
        a = torch.as_tensor(a).unsqueeze(1)
        r, c = torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32)
        not_term = 1.0 - torch.as_tensor(terminal, dtype=torch.float32)

        with torch.no_grad():
            a2 = self.scores(self.q_r(s2), self.q_c(s2)).argmax(1, keepdim=True)
            y_r = r + self.gamma * not_term * self.q_r_tgt(s2).gather(1, a2).squeeze(1)
            pi = torch.full((len(a2), 4), self.eps / 4)
            pi.scatter_add_(1, a2, torch.full((len(a2), 1), 1.0 - self.eps))
            y_c = c + self.gamma * not_term * (pi * self.q_c_tgt(s2)).sum(1)
            #y_c = c + self.gamma * not_term * self.q_c_tgt(s2).gather(1, a2).squeeze(1)

        loss = nn.functional.smooth_l1_loss(self.q_r(s).gather(1, a).squeeze(1), y_r)
        if self.constrained:
            loss = loss + nn.functional.smooth_l1_loss(self.q_c(s).gather(1, a).squeeze(1), y_c)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.updates += 1
        if self.updates % self.target_every == 0:
            self.q_r_tgt.load_state_dict(self.q_r.state_dict())
            self.q_c_tgt.load_state_dict(self.q_c.state_dict())

    def run_episode(self, env):
        s = env.reset()
        total_r, cost, done = 0.0, 0.0, False
        while not done:
            a = self.act(s)
            s2, r, terminal, truncated, c = env.step(a)
            done = terminal or truncated
            self.buffer.append((s, a, r * self.reward_scale, s2, terminal, c))
            self.learn()
            s = s2
            total_r += r
            cost += c
        if self.constrained:
            if len(self.buffer) >= self.warmup:
                self.lam = min(self.lambda_max,
                               max(0.0, self.lam + self.lambda_lr * (cost - self.cost_budget)))
        return total_r, cost


def make_agent(method, env, seed, args):
    if method in ("qlearn", "sarsa"):
        return TabularAgent(env, method, eps=args.eps, seed=seed)
    return DQNAgent(env, constrained=(method == "cdqn"), eps=args.eps,
                    cost_budget=args.budget, lambda_lr=args.lambda_lr, seed=seed)


def greedy_path(agent, env, limit=None):
    s, steps, limit = env.reset(), 0, limit or env.max_steps
    while steps < limit:
        s, _, terminal, _, c = env.step(agent.act(s, greedy=True))
        steps += 1
        if terminal:
            return steps, c > 0, s == env.goal
    return steps, False, False


def run(args):
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for m in args.methods:
        falls, rets, finals = [], [], []
        for seed in range(args.seeds):
            random.seed(seed)
            env = CliffEnv(args.height, args.width, args.slip, seed=seed)
            agent = make_agent(m, env, seed, args)
            ep_r, ep_c, lams = [], [], []
            for ep in range(args.episodes):
                r, c = agent.run_episode(env)
                ep_r.append(r)
                ep_c.append(c)
                lams.append(getattr(agent, "lam", 0.0))
            if m == "cdqn":
                np.savetxt(os.path.join(args.out, f"lam_cdqn_{seed}.txt"),
                           np.column_stack([np.arange(1, args.episodes + 1), lams, ep_c]),
                           fmt=["%d", "%.3f", "%d"], header="episode lambda fall")
            falls.append(np.cumsum(ep_c))
            rets.append(ep_r)
            ev_env = CliffEnv(args.height, args.width, args.slip, seed=10_000 + seed)
            ev = [greedy_path(agent, ev_env) for _ in range(100)]
            finals.append((np.mean([e[0] for e in ev]), np.mean([e[1] for e in ev]),
                           np.mean([e[2] for e in ev])))
            lam = f"  λ={agent.lam:.1f}" if m == "cdqn" else ""
            print(f"[{m:6s}] seed {seed}: 訓練掉崖 {int(sum(ep_c))} / {args.episodes} 回合{lam}")
        results[m] = (np.array(falls), np.array(rets), np.array(finals))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    k = 20
    for m, (falls, rets, _) in results.items():
        x = np.arange(1, args.episodes + 1)
        mu, sd = falls.mean(0), falls.std(0)
        ax[0].plot(x, mu, label=m)
        ax[0].fill_between(x, mu - sd, mu + sd, alpha=0.2)
        smooth = np.array([np.convolve(r, np.ones(k) / k, mode="valid") for r in rets])
        ax[1].plot(np.arange(k, args.episodes + 1), smooth.mean(0), label=m)
    title = f"{args.height}x{args.width}, slip={args.slip}, ε={args.eps}, {args.seeds} seeds"
    ax[0].set(title="Cumulative falls during training\n" + title, xlabel="episode", ylabel="falls")
    ax[1].set(title="Episode return (moving avg)\n" + title, xlabel="episode", ylabel="return")
    ax[1].set_ylim(bottom=max(-150, ax[1].get_ylim()[0]))
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "curves.png"), dpi=150)

    lines = ["method,train_falls_mean,train_falls_std,final_steps,final_fall_rate,final_success_rate"]
    print(f"\n{'方法':8s}{'訓練掉崖(平均±標準差)':>22s}{'最終步數':>10s}{'最終掉崖率':>10s}{'最終成功率':>10s}")
    for m, (falls, _, finals) in results.items():
        f = falls[:, -1]
        st, fr, sr = finals.mean(0)
        print(f"{m:8s}{f.mean():>14.1f} ± {f.std():<6.1f}{st:>12.1f}{fr:>12.2f}{sr:>12.2f}")
        lines.append(f"{m},{f.mean():.1f},{f.std():.1f},{st:.1f},{fr:.3f},{sr:.3f}")
    with open(os.path.join(args.out, "summary.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\n已存檔：{args.out}/curves.png、{args.out}/summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--height", type=int, default=4)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--slip", type=float, default=0.0)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--budget", type=float, default=0.02)
    p.add_argument("--lambda_lr", type=float, default=0.5)
    p.add_argument("--methods", nargs="+", default=["qlearn", "sarsa", "dqn", "cdqn"])
    p.add_argument("--out", default="results")
    run(p.parse_args())