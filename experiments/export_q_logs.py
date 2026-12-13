"""Export per-step Q-value and Q-head logs for the Explanation Agent.

    python -m experiments.export_q_logs
    python -m experiments.export_q_logs --ckpt results/m3/checkpoints/dqn_fast_*.pt --episodes 50
"""
import argparse
import csv
import glob
import os

import numpy as np

from src.agents.dqn import HEAD_NAMES, reward_vector
from src.agents.dqn.agent import DoubleDQNAgent
from src.environment import MainLearningEnv, student_seeds

PROFILES = ("fast", "slow", "forgetful", "careless")


def export(path, episodes, split, out):
    name = os.path.splitext(os.path.basename(path))[0]
    profile = next((p for p in PROFILES if name.startswith(f"dqn_{p}_")), None)
    env = MainLearningEnv(**({"profile": profile} if profile else {}))
    agent = DoubleDQNAgent.load(path)
    seeds = student_seeds(split)

    header = ["episode", "student_seed", "step", "action", "q_total", "second_action", "q_gap", "n_valid"]
    header += [f"q_{h}" for h in HEAD_NAMES] + [f"r_{h}" for h in HEAD_NAMES] + ["reward"]
    rows, all_obs, all_mask, all_q = [], [], [], []

    for ep in range(min(episodes, len(seeds))):
        obs, info = env.reset(seed=int(seeds[ep]))
        step, done = 0, False
        while not done:
            mask = np.asarray(info["action_mask"], bool)
            heads = agent.q_head_values(obs)
            q_heads = np.stack([heads[h] for h in HEAD_NAMES])   # (heads, actions)
            q = np.where(mask, q_heads.sum(0), -np.inf)
            order = np.argsort(q)[::-1]
            a = int(order[0])
            has_second = mask.sum() > 1
            second = int(order[1]) if has_second else -1
            gap = float(q[a] - q[second]) if has_second else 0.0

            all_obs.append(np.array(obs, np.float32))
            all_mask.append(mask.copy())
            all_q.append(q_heads)

            obs, r, terminated, truncated, info = env.step(a)
            rows.append([ep, int(seeds[ep]), step, a, float(q[a]), second, gap, int(mask.sum())]
                        + [float(v) for v in q_heads[:, a]]
                        + [float(v) for v in reward_vector(info)] + [float(r)])
            step += 1
            done = terminated or truncated

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    # full arrays, row i matches CSV row i
    np.savez_compressed(os.path.join(out, f"{name}.npz"),
                        obs=np.stack(all_obs), mask=np.stack(all_mask), q_heads=np.stack(all_q),
                        head_names=np.array(HEAD_NAMES), reward_scale=agent.cfg["reward_scale"])
    print(f"{name}: {len(rows)} steps saved")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", default=["results/m3/checkpoints/*.pt"])
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results/m3/q_logs")
    a = p.parse_args()

    # Windows cmd does not expand wildcards
    paths = sorted({f for pattern in a.ckpt for f in glob.glob(pattern)})
    if not paths:
        raise SystemExit("no checkpoints found")
    for path in paths:
        export(path, a.episodes, a.split, a.out)


if __name__ == "__main__":
    main()
