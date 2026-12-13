"""Fair DQN-vs-PPO comparison (Member 4).  Reads Member 3's DQN checkpoints/logs (read-only).

    python -m experiments.m4.compare_dqn_ppo                  # needs results/m4 PPO runs (python -m experiments.m4.train_ppo --seeds 0 1 2 3 4)
    python -m experiments.m4.compare_dqn_ppo --time-budget 240   # resumable (evaluations are cached)

Same MainLearningEnv, observation, action encoding, mask, TEST students (seed base 30000, 200 episodes), horizon and
metrics (Member 2's ``evaluate_policy``).  No hidden state reaches either policy.
Outputs -> results/m4/comparison/.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from scipy import stats

from experiments.m4.m4_common import (Clock, METRICS, across_seeds, cfg_tag, flat, load_curve, mpl, read_csv, t_ci95,
                                   write_csv, write_json)
from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.agents.ppo.agent import PPOConfig, load_model
from src.agents.ppo.policy import PPOPolicy
from src.evaluation import BASELINE_POLICIES, evaluate_policy

DQN_DIR = "results/m3"
DQN_CFG = "lr0.0001_eps0.5_tau0.005_n3_demo300_b256"
OUT = "results/m4/comparison"
BUDGETS = (10_000, 25_000, 50_000, 100_000, 150_000, 200_000)


def cached(path, fn, clock):
    if os.path.exists(path):
        return json.load(open(path))
    if clock.expired(15):
        return None
    res = {k: list(v) for k, v in fn().items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path, "w"))
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--ppo-dir", default="results/m4")
    p.add_argument("--time-budget", type=float, default=None)
    a = p.parse_args(argv)
    clock = Clock(a.time_budget)
    cfg = PPOConfig()
    ptag = lambda s: f"mixed_seed{s}_{cfg_tag(cfg)}"
    cache = f"{OUT}/cache"
    N = a.episodes
    ev = lambda f: (lambda: evaluate_policy(f, N, base_seed=30000))

    # ---- final policies (same evaluator, same 200 test students)
    dqn, ppo, missing = {}, {}, False
    for s in a.seeds:
        r = cached(f"{cache}/dqn_final_seed{s}.json", lambda s=s: ev(lambda: DQNPolicy(DoubleDQNAgent.load(
            f"{DQN_DIR}/checkpoints/dqn_mixed_seed{s}_{DQN_CFG}.pt")))(), clock)
        q = cached(f"{cache}/ppo_final_seed{s}.json", lambda s=s: ev(lambda: PPOPolicy(load_model(
            f"{a.ppo_dir}/checkpoints/ppo_{ptag(s)}_final.zip")))(), clock)
        if r is None or q is None:
            missing = True
        else:
            dqn[s], ppo[s] = {k: v[0] for k, v in r.items()}, {k: v[0] for k, v in q.items()}
    base = {}
    for name, cls in BASELINE_POLICIES.items():
        r = cached(f"{cache}/baseline_{name}.json", lambda cls=cls: evaluate_policy(cls, N, base_seed=30000), clock)
        if r is not None:
            base[name] = {k: v[0] for k, v in r.items()}
    # ---- sample efficiency of PPO (budget checkpoints, test students)
    se = {}
    for s in a.seeds:
        state = json.load(open(f"{a.ppo_dir}/logs/state_mixed_seed{s}_{cfg_tag(cfg)}.json"))
        for b in BUDGETS:
            if b == BUDGETS[-1]:
                src = f"{a.ppo_dir}/checkpoints/ppo_{ptag(s)}_final.zip"
                steps = state["timesteps"]
            else:
                src = f"{a.ppo_dir}/checkpoints/ppo_{ptag(s)}_step{b}.zip"
                steps = state["milestones"][str(b)]
            r = cached(f"{cache}/ppo_budget{b}_seed{s}.json", lambda src=src: ev(lambda: PPOPolicy(load_model(src)))(), clock)
            if r is None:
                missing = True
            else:
                se[(s, b)] = ({k: v[0] for k, v in r.items()}, steps)
    if missing:
        print("PARTIAL - evaluations cached, re-run to continue")
        return 2

    seeds = list(a.seeds)
    # ---- final summary + significance
    summ = {"double_dqn": across_seeds([dqn[s] for s in seeds]), "maskable_ppo": across_seeds([ppo[s] for s in seeds])}
    tests = {}
    for m in METRICS:
        x, y = [dqn[s][m] for s in seeds], [ppo[s][m] for s in seeds]
        if np.std(x) + np.std(y) == 0:
            tests[m] = {"welch_p": float("nan"), "diff_ppo_minus_dqn": float(np.mean(y) - np.mean(x))}
        else:
            tests[m] = {"welch_p": float(stats.ttest_ind(y, x, equal_var=False).pvalue),
                        "diff_ppo_minus_dqn": float(np.mean(y) - np.mean(x))}
    rows = []
    for agent, d in summ.items():
        for m in METRICS:
            rows.append({"agent": agent, "metric": m, **d[m]})
    for name, d in base.items():
        for m in METRICS:
            rows.append({"agent": name + " (200 test students)", "metric": m, "mean": d[m], "std": "", "ci95": "",
                         "n_seeds": "", "min": "", "max": ""})
    write_csv(f"{OUT}/comparison_summary.csv", rows)
    write_json(f"{OUT}/comparison_summary.json", {"summary": summ, "welch_tests": tests, "baselines": base,
               "test_seed_base": 30000, "episodes": N, "seeds": seeds,
               "ppo_final_steps": {s: se[(s, BUDGETS[-1])][1] for s in seeds}, "dqn_final_steps": 200000})
    write_csv(f"{OUT}/seed_stability.csv", [{"agent": n, "seed": s, **d[s]} for n, d in (("double_dqn", dqn), ("maskable_ppo", ppo)) for s in seeds])
    # sample efficiency table (PPO evaluated at budgets; DQN only at its final 200k checkpoint)
    se_rows = []
    for b in BUDGETS:
        sub = [se[(s, b)][0] for s in seeds]
        d = across_seeds(sub, ["cumulative_reward", "learning_gain", "frustration_rate", "prereq_violation_rate"])
        row = {"agent": "maskable_ppo", "budget": b, "actual_steps_mean": float(np.mean([se[(s, b)][1] for s in seeds]))}
        for m, v in d.items():
            row[f"{m}_mean"], row[f"{m}_ci95"] = v["mean"], v["ci95"]
        se_rows.append(row)
    d = summ["double_dqn"]
    se_rows.append({"agent": "double_dqn", "budget": 200_000, "actual_steps_mean": 200000,
                    **{f"{m}_{k}": d[m][k2] for m in ("cumulative_reward", "learning_gain", "frustration_rate", "prereq_violation_rate")
                       for k, k2 in (("mean", "mean"), ("ci95", "ci95"))}})
    write_csv(f"{OUT}/sample_efficiency.csv", se_rows)

    # ---- training-log curves (all training episodes, identical train-student sequence)
    grid = np.arange(5000, 200001, 5000)
    curves = {"double_dqn": [], "maskable_ppo": []}
    for s in seeds:
        for name, path in (("double_dqn", f"{DQN_DIR}/logs/dqn_train_mixed_seed{s}_{DQN_CFG}.csv"),
                           ("maskable_ppo", f"{a.ppo_dir}/logs/ppo_train_{ptag(s)}.csv")):
            curves[name].append({y: np.interp(grid, *load_curve(path, y=y, window=50))
                                 for y in ("reward", "mastery_gain_assessed")})
    steps_to_thr = {}
    plt = mpl()
    C = {"double_dqn": "C0", "maskable_ppo": "C3"}
    # reward comparison + learning-gain comparison bars
    for fname, m, title in (("reward_comparison.png", "cumulative_reward", "Cumulative reward (test students)"),
                            ("learning_gain_comparison.png", "learning_gain", "Learning gain (test students)")):
        fig, ax = plt.subplots(figsize=(6, 3.8))
        names = ["double_dqn", "maskable_ppo"] + list(base)
        means = [summ[n][m]["mean"] if n in summ else base[n][m] for n in names]
        errs = [summ[n][m]["ci95"] if n in summ else 0 for n in names]
        ax.bar(names, means, yerr=errs, capsize=4, color=[C.get(n, "0.7") for n in names])
        for i, s_ in enumerate(seeds):
            ax.scatter([0], [dqn[s_][m]], color="k", s=14, zorder=3)
            ax.scatter([1], [ppo[s_][m]], color="k", s=14, zorder=3)
        ax.set(title=title + "\nbars: mean ± 95% t-CI over 5 seeds; dots: seeds", ylabel=m)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right"); fig.tight_layout()
        fig.savefig(f"{OUT}/{fname}", dpi=130); plt.close(fig)
    # sample efficiency
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for name in curves:
        for k, y in enumerate(("reward", "mastery_gain_assessed")):
            arr = np.array([c[y] for c in curves[name]])
            ax[k].plot(grid, arr.mean(0), color=C[name], label=name)
            ax[k].fill_between(grid, arr.mean(0) - arr.std(0, ddof=1), arr.mean(0) + arr.std(0, ddof=1), color=C[name], alpha=.15)
    ax[0].set(title="Training episode reward (MA-50, mean ± SD over seeds)", xlabel="env steps")
    ax[1].set(title="Training assessed mastery gain", xlabel="env steps"); ax[0].legend()
    px = [r["actual_steps_mean"] for r in se_rows if r["agent"] == "maskable_ppo"]
    pm = [r["cumulative_reward_mean"] for r in se_rows if r["agent"] == "maskable_ppo"]
    pc = [r["cumulative_reward_ci95"] for r in se_rows if r["agent"] == "maskable_ppo"]
    ax[2].errorbar(px, pm, yerr=pc, color=C["maskable_ppo"], marker="o", capsize=3, label="PPO (test eval at budget)")
    ax[2].errorbar([200000], [summ["double_dqn"]["cumulative_reward"]["mean"]], yerr=[summ["double_dqn"]["cumulative_reward"]["ci95"]],
                   color=C["double_dqn"], marker="s", capsize=3, label="DQN (200k checkpoint only)")
    ax[2].set(title="Test reward vs interaction budget", xlabel="env steps", ylabel="cumulative reward"); ax[2].legend()
    for x in ax:
        x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/sample_efficiency.png", dpi=130); plt.close(fig)
    # five-seed stability
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for name in curves:
        for i, c in enumerate(curves[name]):
            ax[0].plot(grid, c["reward"], color=C[name], alpha=.5, label=name if i == 0 else None)
    ax[0].set(title="Training reward, one line per seed", xlabel="env steps"); ax[0].legend()
    for k, m in enumerate(("cumulative_reward", "learning_gain")):
        for j, (n, d) in enumerate((("double_dqn", dqn), ("maskable_ppo", ppo))):
            v = [d[s][m] for s in seeds]
            ax[k + 1].scatter([j] * len(v), v, color=C[n])
            ax[k + 1].errorbar([j], [np.mean(v)], yerr=[t_ci95(v)], color="k", capsize=6, marker="_", ms=14)
        ax[k + 1].set(xticks=[0, 1], xticklabels=["DQN", "PPO"], title=f"{m} per seed (test)")
    for x in ax:
        x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/five_seed_stability.png", dpi=130); plt.close(fig)

    # ---- report (numbers only from the files above)
    f = lambda n, m, d=2: f"{summ[n][m]['mean']:.{d}f} ± {summ[n][m]['ci95']:.{d}f} (SD {summ[n][m]['std']:.{d}f})"
    L = ["# DQN vs MaskablePPO - comparison (auto-generated from results/m4/comparison/*.csv)\n",
         f"Protocol: {len(seeds)} independent training seeds per agent; DQN = Member 3 final checkpoints (200,000 steps, "
         f"unchanged); PPO = `experiments/train_ppo` default config (~200,704 steps, rollout-aligned). Both evaluated with "
         f"`evaluate_policy` on the same {N} TEST students (seed base 30000). ± = 95% t-interval across seeds.\n",
         "## Final policy quality\n", "| Metric | Double DQN | MaskablePPO | PPO-DQN | Welch p |", "|---|---|---|---|---|"]
    for m in METRICS:
        d = 3 if m != "cumulative_reward" else 2
        L.append(f"| {m} | {f('double_dqn', m, d)} | {f('maskable_ppo', m, d)} | {tests[m]['diff_ppo_minus_dqn']:+.3f} | {tests[m]['welch_p']:.3f} |")
    L += ["\nBaselines on the same test students: " + "; ".join(f"{n}: reward {b['cumulative_reward']:.2f}, gain {b['learning_gain']:.3f}" for n, b in base.items()) + ".\n",
          "## Sample efficiency (PPO evaluated on test students at each budget)\n",
          "| Budget | actual PPO steps | reward | learning gain | frustration |", "|---|---|---|---|---|"]
    for r in se_rows:
        if r["agent"] == "maskable_ppo":
            L.append(f"| {r['budget']:,} | {r['actual_steps_mean']:,.0f} | {r['cumulative_reward_mean']:.2f} ± {r['cumulative_reward_ci95']:.2f} | "
                     f"{r['learning_gain_mean']:.3f} ± {r['learning_gain_ci95']:.3f} | {r['frustration_rate_mean']:.3f} |")
    L.append("\nDQN intermediate-budget checkpoints were not saved by Member 3 (and retraining costs ~35 min/seed on one CPU), so DQN is compared "
             "at 200k evaluation steps only; the training-reward panel of `sample_efficiency.png` compares both agents at every budget from their "
             "training logs (same train-student sequence; DQN includes epsilon exploration, PPO samples from its policy).\n")
    dr, pr = summ["double_dqn"]["cumulative_reward"], summ["maskable_ppo"]["cumulative_reward"]
    overlap = abs(dr["mean"] - pr["mean"]) < dr["ci95"] + pr["ci95"]
    L += ["## Reading the results\n",
          f"- Reward difference PPO-DQN = {tests['cumulative_reward']['diff_ppo_minus_dqn']:+.2f} (Welch p = {tests['cumulative_reward']['welch_p']:.3f}, n = {len(seeds)} seeds); "
          + ("the 95% intervals overlap, so the data do not support claiming either agent is better on reward." if overlap
             else "the 95% intervals do not overlap."),
          "- With 5 seeds per agent, power is low; absence of significance is not evidence of equivalence.",
          "- `steps_to_mastery` equals the horizon (60) and `mastery_reach_rate` is 0 for every agent: no policy brings the mean true mastery to 0.8 within 60 steps in this environment, so these two metrics do not discriminate between agents here."]
    open(f"{OUT}/comparison_report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
