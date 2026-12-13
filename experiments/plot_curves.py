"""Plot training curves (mean and 95% CI across seeds) from the CSV logs.

    python -m experiments.plot_curves
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common_m3 import ci95, split_tag

PANELS = [("reward", "Episode reward"),
          ("mastery_gain_assessed", "Mastery gain per episode"),
          ("prereq_violation_rate", "Prerequisite violation rate")]


def smooth(x, window):
    window = min(window, len(x))
    return np.convolve(x, np.ones(window) / window, mode="valid")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/m3")
    p.add_argument("--window", type=int, default=100)
    a = p.parse_args()

    groups = defaultdict(dict)
    for path in glob.glob(os.path.join(a.dir, "logs", "dqn_train_*.csv")):
        parts = split_tag(os.path.basename(path)[len("dqn_train_"):-4])
        if not parts:
            continue
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            profile, seed, config = parts
            groups[(profile, config)][seed] = rows
    if not groups:
        raise SystemExit(f"no training logs in {a.dir}/logs")

    out = os.path.join(a.dir, "plots")
    os.makedirs(out, exist_ok=True)
    for (profile, config), runs in sorted(groups.items()):
        n = min(len(r) for r in runs.values())
        window = min(a.window, n)
        steps = np.array([float(r["timesteps"]) for r in next(iter(runs.values()))[:n]])[window - 1:]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, (column, title) in zip(axes, PANELS):
            curves = np.stack([smooth(np.array([float(r[column]) for r in runs[s][:n]]), window)
                               for s in sorted(runs)])
            mean, half = curves.mean(0), ci95(curves)
            ax.plot(steps, mean)
            if len(runs) > 1:
                ax.fill_between(steps, mean - half, mean + half, alpha=0.25)
            ax.set_title(title)
            ax.set_xlabel("Environment steps")
            ax.grid(alpha=0.3)
        axes[2].set_ylim(-0.02, max(0.05, axes[2].get_ylim()[1]))
        band = ", band = 95% CI" if len(runs) > 1 else ""
        fig.suptitle(f"Double DQN, {profile} ({len(runs)} seed(s), {window}-episode average{band})")
        fig.tight_layout()
        name = os.path.join(out, f"curves_{profile}_{config}.png")
        fig.savefig(name, dpi=150)
        plt.close(fig)
        print(f"saved {name} (seeds {sorted(runs)})")


if __name__ == "__main__":
    main()
