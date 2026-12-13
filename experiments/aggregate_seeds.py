"""Combine eval_*.json files into mean and 95% CI tables.

    python -m experiments.aggregate_seeds
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

from experiments.common_m3 import ci95, split_tag

METRICS = ["cumulative_reward", "learning_gain", "steps_to_mastery",
           "prereq_violation_rate", "frustration_rate"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/m3")
    a = p.parse_args()

    groups = defaultdict(dict)
    for path in glob.glob(os.path.join(a.dir, "eval_*.json")):
        parts = split_tag(os.path.basename(path)[5:-5])
        if parts:
            profile, seed, config = parts
            with open(path) as f:
                groups[(profile, config)][seed] = json.load(f)
    if not groups:
        raise SystemExit(f"no eval_*.json files in {a.dir}")

    rows = []
    for (profile, config), runs in sorted(groups.items()):
        seeds = sorted(runs)
        for policy in runs[seeds[0]]:
            row = {"profile": profile, "config": config, "policy": policy, "n_seeds": len(seeds)}
            # DQN: CI over training seeds. Baselines (or 1 seed): CI over test students.
            over_seeds = policy == "double_dqn" and len(seeds) > 1
            row["ci_over"] = "seeds" if over_seeds else "students"
            for m in METRICS:
                means = [runs[s][policy][m][0] for s in seeds]
                inner = [runs[s][policy][m][1] for s in seeds]
                row[m] = round(float(np.mean(means)), 4)
                row[m + "_ci95"] = round(float(ci95(means) if over_seeds else np.mean(inner)), 4)
            rows.append(row)

    out_csv = os.path.join(a.dir, "summary_seeds.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = []
    for key in sorted(groups):
        profile, config = key
        lines += [f"## {profile} ({len(groups[key])} seed(s): {sorted(groups[key])})", "", f"Config: `{config}`", "",
                  "| Policy | Reward | Learning gain | Steps to 80% | Violation rate | Frustration | CI over |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            if (r["profile"], r["config"]) == key:
                lines.append(
                    f"| {r['policy']} | {r['cumulative_reward']:.2f} ± {r['cumulative_reward_ci95']:.2f} "
                    f"| {r['learning_gain']:.3f} ± {r['learning_gain_ci95']:.3f} "
                    f"| {r['steps_to_mastery']:.1f} | {r['prereq_violation_rate']:.3f} "
                    f"| {r['frustration_rate']:.3f} ± {r['frustration_rate_ci95']:.3f} | {r['ci_over']} |")
        lines.append("")
    text = "\n".join(lines)
    out_md = os.path.join(a.dir, "summary_seeds.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"saved {out_csv} and {out_md}")


if __name__ == "__main__":
    main()
