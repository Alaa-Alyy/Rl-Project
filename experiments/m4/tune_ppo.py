"""PPO hyper-parameter study (Member 4): one-at-a-time sweep around the default, selected on VALIDATION students.

    python -m experiments.tune_ppo --steps 30000 --seeds 0 1 --time-budget 240      # resumable, re-run until complete

The TEST population (seed base 30000) is never touched here: runs are scored on 100 validation students
(seed base 20000).  Outputs -> results/m4/hyperparameters/ (hyperparameter_results.csv, hyperparameter_summary.md,
best_config.json, tuning_plots.png).  A one-factor-at-a-time search ignores interactions, and 30k-step / 2-seed runs
are noisy: the selection is a recommendation to confirm with a longer multi-seed run, not a proven optimum.
"""
import argparse
import dataclasses
import json
import os

import numpy as np

from experiments.m4.m4_common import Clock, cfg_tag, eval_checkpoint, fit_ppo, flat, mpl, read_csv, run_tag, t_ci95, write_csv, write_json
from src.agents.ppo.agent import PPOConfig

OUT = "results/m4/hyperparameters"
GRID = {"lr": [1e-4, 3e-4, 5e-4], "n_steps": [512, 1024, 2048], "batch_size": [64, 128, 256],
        "ent_coef": [0.0, 0.01, 0.02], "gamma": [0.95, 0.99], "gae_lambda": [0.90, 0.95, 0.98],
        "clip_range": [0.1, 0.2, 0.3]}


def configs(steps):
    base = PPOConfig(steps=steps)
    out = [("base", None, base)]
    for k, vals in GRID.items():
        for v in vals:
            if getattr(base, k) != v:
                out.append((f"{k}={v:g}", k, dataclasses.replace(base, **{k: v})))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--val-episodes", type=int, default=100)
    p.add_argument("--time-budget", type=float, default=None)
    a = p.parse_args(argv)
    clock = Clock(a.time_budget)
    cfgs = configs(a.steps)
    rows = []
    for name, param, cfg in cfgs:
        for s in a.seeds:
            st = fit_ppo("hp", s, cfg, OUT, {}, clock)
            if not st["done"]:
                print(f"PARTIAL at {name} seed {s} - re-run"); return 2
            tag = run_tag("hp", s, cfg)
            cp = f"{OUT}/cache/{tag}.json"
            if os.path.exists(cp):
                ev = json.load(open(cp))
            else:
                if clock.expired(20):
                    print("PARTIAL eval - re-run"); return 2
                ev = flat(eval_checkpoint(f"{OUT}/checkpoints/ppo_{tag}_final.zip", a.val_episodes, "validation"))
                os.makedirs(os.path.dirname(cp), exist_ok=True); json.dump(ev, open(cp, "w"))
            lg = read_csv(f"{OUT}/logs/ppo_train_{tag}.csv")
            tail = lg[-max(len(lg) // 5, 1):]
            rows.append({"config": name, "param": param or "", "seed": s, **{k: v for k, v in cfg.as_dict().items() if k != "net_arch"},
                         "val_reward": ev["cumulative_reward"], "val_gain": ev["learning_gain"],
                         "val_frustration": ev["frustration_rate"], "val_violation": ev["prereq_violation_rate"],
                         "train_reward_last20pct": float(np.mean([float(r["reward"]) for r in tail])),
                         "train_steps": st["timesteps"]})
    write_csv(f"{OUT}/hyperparameter_results.csv", rows)
    agg = []
    for name, param, cfg in cfgs:
        sub = [r for r in rows if r["config"] == name]
        agg.append({"config": name, **{m: float(np.mean([r[m] for r in sub])) for m in ("val_reward", "val_gain", "val_frustration", "train_reward_last20pct")},
                    "val_reward_ci95": t_ci95([r["val_reward"] for r in sub]), "val_gain_ci95": t_ci95([r["val_gain"] for r in sub])})
    best = max(agg, key=lambda r: r["val_reward"])
    best_cfg = next(c for n, _, c in cfgs if n == best["config"])
    base_row = next(r for r in agg if r["config"] == "base")
    write_json(f"{OUT}/best_config.json", {"selected": best["config"], "config": best_cfg.as_dict(), "validation": best,
               "base_validation": base_row, "note": "one-factor-at-a-time, validation students, short budget; confirm with long runs"})
    L = ["# PPO hyper-parameter study (validation students)\n",
         f"One-factor-at-a-time sweep around the default (lr 3e-4, rollout 1024, batch 128, entropy 0.01, gamma 0.95, lambda 0.95, clip 0.2); "
         f"{a.steps:,} steps, seeds {a.seeds}, {a.val_episodes} validation students (seed base 20000). ± = 95% t-interval over seeds "
         f"(n={len(a.seeds)}, so intervals are very wide).\n",
         "| Config | val reward | val gain | val frustration | train reward (last 20%) |", "|---|---|---|---|---|"]
    for r in sorted(agg, key=lambda r: -r["val_reward"]):
        L.append(f"| {r['config']} | {r['val_reward']:.2f} ± {r['val_reward_ci95']:.2f} | {r['val_gain']:.3f} ± {r['val_gain_ci95']:.3f} | {r['val_frustration']:.3f} | {r['train_reward_last20pct']:.2f} |")
    L += ["", f"Highest mean validation reward: **{best['config']}** ({best['val_reward']:.2f}) vs default {base_row['val_reward']:.2f}."]
    clear = abs(best["val_reward"] - base_row["val_reward"]) > best["val_reward_ci95"] + base_row["val_reward_ci95"]
    L.append("The difference to the default is " + ("larger than the combined intervals." if clear else
             "NOT larger than the combined 95% intervals, so it is not statistically distinguishable from the default with this budget."))
    open(f"{OUT}/hyperparameter_summary.md", "w").write("\n".join(L) + "\n")
    plt = mpl()
    fig, axs = plt.subplots(2, 4, figsize=(17, 7))
    for ax, (k, vals) in zip(axs.flat, GRID.items()):
        ys, es = [], []
        for v in vals:
            nm = "base" if getattr(PPOConfig(), k) == v else f"{k}={v:g}"
            r = next(x for x in agg if x["config"] == nm)
            ys.append(r["val_reward"]); es.append(r["val_reward_ci95"])
        ax.errorbar(range(len(vals)), ys, yerr=es, marker="o", capsize=4)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels([f"{v:g}" for v in vals]); ax.set_title(k); ax.grid(alpha=.3)
    axs.flat[-1].axis("off")
    fig.suptitle(f"Validation reward by hyper-parameter ({a.steps:,} steps; mean ± 95% CI over {len(a.seeds)} seeds)")
    fig.tight_layout(); fig.savefig(f"{OUT}/tuning_plots.png", dpi=120); plt.close(fig)
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
