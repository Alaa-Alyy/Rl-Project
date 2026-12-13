"""Member 4 ablations plus the Member 5 progress-monitor evaluation.

    python -m experiments.run_ablations --steps 50000 --seeds 0 1 2 --time-budget 240   # resumable, re-run until complete
    python run_ablations.py --monitor-only --episodes 200

A  without action masking   MaskablePPO(mask) vs PPO that sees all 80 actions (env unchanged, invalid picks penalised)
B  Progress-Monitor forced revisions on/off, same trained policy and test students
C  without forgetting       MainLearningEnv(forgetting=False) vs normal (trained and cross-evaluated)

Masked/normal reference runs reuse the default-config checkpoint saved at the same budget by experiments.train_ppo
(``ppo_mixed_seed{s}_..._step50000.zip``), so no run is duplicated.  Outputs -> results/m4/ablations/.
"""
import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from src.agents.ppo.envs import RecordingEnv
from src.agents.ppo.policy import PPOPolicy as RootPPOPolicy
from src.environment.config import TEST_SEED_BASE
from src.multiagent.progress_monitor import ProgressMonitorAdapter

try:
    from experiments.m4.m4_common import (Clock, EXTRA, METRICS, across_seeds, cfg_tag, evaluate_extended, fit_ppo,
                                       flat, mpl, run_tag, t_ci95, write_csv, write_json, metadata)
    from src.agents.ppo.agent import PPOConfig, load_model
    from src.agents.ppo.policy import PPOPolicy
    LEGACY_IMPORT_ERROR = None
except ImportError as exc:
    LEGACY_IMPORT_ERROR = exc

OUT = "results/m4/ablations"
MAIN = "results/m4"
SHOW = ["cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate", "mastery_reach_rate",
        "steps_to_mastery", "retention_ratio", "forgetting_events", "revision_frequency", "final_mastery"]

HANDOFF = """Experiment B is implemented by ProgressMonitorAdapter and evaluated with the same final mixed PPO checkpoints and
the same TEST_SEED_BASE + episode student seeds in monitor-on and monitor-off conditions. The adapter exposes
override(obs, info, proposed_action), update(reward, info), and a per-episode forced-revision count. It only consumes
estimated mastery, action mask, and visible transition fields; it never reads info["hidden"]. See results/m5/monitor_ablation_summary.csv
and docs/m5/README.md for the measured results."""
PROGRESS_MONITOR_FACTORY = ProgressMonitorAdapter
ROOT = Path(__file__).resolve().parent


def mean_ci(rows, m):
    v = [r[m] for r in rows]
    return float(np.mean(v)), t_ci95(v)


def _monitor_summary(rows):
    """Summarize each checkpoint/monitor condition over its test episodes."""
    metrics = ("learning_gain", "cumulative_reward", "frustration_rate", "retention_ratio",
               "forgetting_events", "revision_frequency", "forced_revisions", "forced_revision_frequency")
    groups = {}
    for row in rows:
        key = (row["checkpoint"], row["policy_seed"], row["monitor_enabled"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        summary = {
            "checkpoint": key[0],
            "policy_seed": key[1],
            "monitor_enabled": key[2],
            "n_episodes": len(group),
        }
        for metric in metrics:
            values = np.asarray([row[metric] for row in group], dtype=float)
            ci = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_ci95"] = float(ci)
        summaries.append(summary)
    return summaries


def _write_monitor_csv(path, rows):
    """Write progress-monitor ablation rows to a CSV file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_monitor_ablation(episodes):
    """Evaluate every final mixed PPO checkpoint with the monitor on and off."""
    if episodes < 1:
        raise ValueError("episodes must be at least one")
    checkpoint_pattern = re.compile(r"^ppo_mixed_seed(\d+)_.*_final\.zip$")
    checkpoints = []
    for path in sorted(ROOT.glob("*.zip")):
        match = checkpoint_pattern.match(path.name)
        if match:
            checkpoints.append((path, int(match.group(1))))
    if not checkpoints:
        raise FileNotFoundError(f"no final mixed PPO checkpoints found in {ROOT}")

    episode_rows = []
    for checkpoint, policy_seed in checkpoints:
        model = MaskablePPO.load(str(checkpoint), device="cpu")
        for monitor_enabled in (False, True):
            for index in range(episodes):
                seed = TEST_SEED_BASE + index
                env = RecordingEnv()
                obs, info = env.reset(seed=seed)
                policy = RootPPOPolicy(model, deterministic=True, use_mask=True)
                policy.reset()
                monitor = PROGRESS_MONITOR_FACTORY(env, enabled=monitor_enabled)
                monitor.reset(info["estimated_mastery"])
                initial_mastery = float(np.mean(env.initial_true_mastery))
                steps_to_mastery = 60
                cumulative_reward = 0.0
                violations = 0
                frustrations = 0
                steps = 0
                final_mastery = initial_mastery

                while True:
                    mask = np.asarray(info["action_mask"], dtype=bool)
                    proposed_action = policy.predict(obs, mask)
                    action = monitor.override(obs, info, proposed_action)
                    if not 0 <= action < mask.size or not mask[action]:
                        raise ValueError(f"progress monitor selected masked or out-of-range action {action}")
                    next_obs, reward, terminated, truncated, next_info = env.step(action)
                    steps += 1
                    cumulative_reward += float(reward)
                    violations += int(next_info["prereq_violation"])
                    frustrations += int(next_info["frustrated"])
                    final_mastery = float(np.mean(next_info["hidden"]["true_mastery"]))
                    if steps_to_mastery == 60 and final_mastery >= 0.8:
                        steps_to_mastery = steps
                    monitor.update(reward, next_info)
                    obs, info = next_obs, next_info
                    if terminated or truncated:
                        break

                extra = env.extra_metrics()
                episode_rows.append({
                    "checkpoint": checkpoint.name,
                    "policy_seed": policy_seed,
                    "monitor_enabled": monitor_enabled,
                    "student_seed": seed,
                    "steps": steps,
                    "steps_to_mastery": steps_to_mastery,
                    "learning_gain": (final_mastery - initial_mastery) / max(1e-6, 1.0 - initial_mastery),
                    "cumulative_reward": cumulative_reward,
                    "prereq_violation_rate": violations / max(steps, 1),
                    "frustration_rate": frustrations / max(steps, 1),
                    "forced_revisions": monitor.forced_revisions,
                    "forced_revision_frequency": monitor.forced_revisions / max(steps, 1),
                    **extra,
                })

    output_dir = ROOT / "results" / "m5"
    _write_monitor_csv(output_dir / "monitor_ablation_episodes.csv", episode_rows)
    summaries = _monitor_summary(episode_rows)
    _write_monitor_csv(output_dir / "monitor_ablation_summary.csv", summaries)
    for row in summaries:
        print(
            f"{row['checkpoint']} monitor={row['monitor_enabled']} n={row['n_episodes']} "
            f"gain={row['learning_gain_mean']:.4f} +/- {row['learning_gain_ci95']:.4f} "
            f"forced/episode={row['forced_revisions_mean']:.3f}"
        )
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--time-budget", type=float, default=None)
    p.add_argument("--monitor-only", action="store_true", help="run Ablation B without training other conditions")
    a = p.parse_args(argv)
    if a.monitor_only:
        return _run_monitor_ablation(a.episodes)
    if LEGACY_IMPORT_ERROR is not None:
        raise RuntimeError("A/C ablations require the documented src.agents.ppo package") from LEGACY_IMPORT_ERROR
    clock = Clock(a.time_budget)
    base_cfg = PPOConfig()
    cfg = PPOConfig(steps=a.steps)
    nomask_cfg = PPOConfig(steps=a.steps, use_masking=False)
    N, seeds = a.episodes, a.seeds
    budget_key = {50_000: "step50000"}.get(a.steps)
    # ---- training (resumable)
    ckpts = {}
    for s in seeds:
        ref = f"{MAIN}/checkpoints/ppo_{run_tag('mixed', s, base_cfg)}_{budget_key}.zip" if budget_key else None
        if ref and os.path.exists(ref):
            ckpts[("masked", s)] = ref
        else:
            st = fit_ppo("abl_masked", s, cfg, OUT, {}, clock)
            if st["done"]:
                ckpts[("masked", s)] = f"{OUT}/checkpoints/ppo_{st['tag']}_final.zip"
        st = fit_ppo("abl_nomask", s, nomask_cfg, OUT, {}, clock)
        if st["done"]:
            ckpts[("nomask", s)] = f"{OUT}/checkpoints/ppo_{st['tag']}_final.zip"
        st = fit_ppo("abl_nofgt", s, cfg, OUT, {"forgetting": False}, clock)
        if st["done"]:
            ckpts[("nofgt", s)] = f"{OUT}/checkpoints/ppo_{st['tag']}_final.zip"
    # ---- evaluation matrix: (condition name, checkpoint family, env_kwargs, use_mask)
    conds = [("A1 masked | forgetting on", "masked", {}, True),
             ("A2 NO MASK | forgetting on", "nomask", {}, False),
             ("C1 forgetting on (trained on, tested on)", "masked", {}, True),
             ("C2 forgetting OFF (trained off, tested off)", "nofgt", {"forgetting": False}, True),
             ("C3 trained ON, tested OFF", "masked", {"forgetting": False}, True),
             ("C4 trained OFF, tested ON", "nofgt", {}, True)]
    per = {}
    for name, fam, kw, um in conds:
        for s in seeds:
            if (fam, s) not in ckpts:
                continue
            key = "".join(c for c in json.dumps(kw, sort_keys=True) if c.isalnum() or c in "_-") or "default"
            cp = f"{OUT}/cache/{fam}_{s}_{key}_{N}_{a.steps}.json"
            if os.path.exists(cp):
                per[(name, s)] = json.load(open(cp))
                continue
            if clock.expired(25):
                continue
            model = load_model(ckpts[(fam, s)])
            summ, _ = evaluate_extended(lambda: PPOPolicy(model, use_mask=um), N, "test", kw)
            per[(name, s)] = flat(summ)
            os.makedirs(os.path.dirname(cp), exist_ok=True)
            json.dump(per[(name, s)], open(cp, "w"))
    need = sum(1 for _, fam, _, _ in conds for s in seeds)
    if len(per) < need or len(ckpts) < 3 * len(seeds):
        print(f"PARTIAL: {len(ckpts)}/{3 * len(seeds)} checkpoints, {len(per)}/{need} evaluations - re-run to continue")
        return 2
    # ---- summary
    rows, js = [], {}
    for name, *_ in conds:
        runs = [per[(name, s)] for s in seeds]
        js[name] = {m: {"mean": mean_ci(runs, m)[0], "ci95": mean_ci(runs, m)[1]} for m in SHOW}
        rows.append({"condition": name, "n_seeds": len(seeds),
                     **{f"{m}_{k}": js[name][m][k] for m in SHOW for k in ("mean", "ci95")}})
    rows.append({"condition": "B  without Progress-Monitor forced revisions", "n_seeds": 0,
                 "cumulative_reward_mean": "BLOCKED/PENDING"})
    write_csv(f"{OUT}/ablation_summary.csv", rows)
    write_json(f"{OUT}/ablation_summary.json", {"results": js, "B": {"status": "BLOCKED/PENDING", "handoff": HANDOFF},
               "steps": a.steps, "seeds": seeds, "test_episodes": N,
               "configs": {"standard": cfg.as_dict(), "no_mask": nomask_cfg.as_dict()}, "meta": metadata()})
    # paired differences (same seed index / same students)
    def diff(c1, c2, m):
        d = [per[(c2, s)][m] - per[(c1, s)][m] for s in seeds]
        return float(np.mean(d)), t_ci95(d)
    L = ["# Ablation results (auto-generated; reduced budget)\n",
         f"{a.steps:,}-step PPO runs, seeds {seeds}, {N} TEST students (seed base 30000); mean ± 95% t-interval over seeds. "
         "Same students for every condition. Small budget and 3 seeds: treat as a pilot.\n",
         "| Condition | reward | gain | violation | frustration | reach | retention | forget events | revision freq |", "|---|---|---|---|---|---|---|---|---|"]
    for name, *_ in conds:
        r = js[name]
        L.append(f"| {name} | " + " | ".join(f"{r[m]['mean']:.3f} ± {r[m]['ci95']:.3f}" for m in
                 ["cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate", "mastery_reach_rate",
                  "retention_ratio", "forgetting_events", "revision_frequency"]) + " |")
    L += ["| B without forced revisions | BLOCKED/PENDING | | | | | | | |", ""]
    for title, c1, c2 in (("A: removing the mask (A2 - A1)", "A1 masked | forgetting on", "A2 NO MASK | forgetting on"),
                          ("C: removing forgetting, retrained agent (C2 - C1)", "C1 forgetting on (trained on, tested on)", "C2 forgetting OFF (trained off, tested off)")):
        L.append(f"**{title}** (paired by seed): " + "; ".join(
            f"{m} {diff(c1, c2, m)[0]:+.3f} ± {diff(c1, c2, m)[1]:.3f}" for m in
            ("cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate", "revision_frequency")) + "\n")
    # training-time cost of removing the mask (training logs, stochastic policy, train students)
    def train_stats(path, lo, hi):
        r = [x for x in __import__("experiments.m4.m4_common", fromlist=["read_csv"]).read_csv(path) if lo < float(x["timesteps"]) <= hi]
        return (np.mean([float(x["prereq_violation_rate"]) for x in r]), np.mean([float(x["reward"]) for x in r])) if r else (float("nan"),) * 2
    import glob
    tr = {"masked": [], "nomask": []}
    for s in seeds:
        tr["masked"].append(f"{MAIN}/logs/ppo_train_{run_tag('mixed', s, base_cfg)}.csv")
        tr["nomask"].append(glob.glob(f"{OUT}/logs/ppo_train_{run_tag('abl_nomask', s, nomask_cfg)}.csv")[0])
    L += ["## Training-time effect of masking (episode logs, stochastic policy, mean over seeds)\n",
          "| Window (env steps) | violation rate masked | violation rate no mask | train reward masked | train reward no mask |", "|---|---|---|---|---|"]
    tdata = {}
    for lo, hi in ((0, 10_000), (10_000, 25_000), (25_000, 50_200)):
        st = {k: [train_stats(pth, lo, hi) for pth in v] for k, v in tr.items()}
        tdata[f"{lo}-{hi}"] = {k: [list(map(float, x)) for x in v] for k, v in st.items()}
        L.append(f"| {lo:,}-{hi:,} | " + " | ".join(f"{np.mean([x[i] for x in st[k]]):.3f}" for i in (0, 0) for k in ()) +
                 f"{np.mean([x[0] for x in st['masked']]):.3f} | {np.mean([x[0] for x in st['nomask']]):.3f} | "
                 f"{np.mean([x[1] for x in st['masked']]):.2f} | {np.mean([x[1] for x in st['nomask']]):.2f} |")
    L.append("")
    write_json(f"{OUT}/ablation_training_effect.json", tdata)
    L += ["Note: steps_to_mastery is 60 and mastery_reach_rate 0 in every condition (no policy reaches mean true mastery 0.8 in 60 steps).",
          "Retention ratio = final true mastery / peak true mastery summed over topics (1.0 = nothing lost); forgetting events = topics forgotten during the episode.\n",
          "## Experiment B\n", HANDOFF]
    open(f"{OUT}/ablation_report.md", "w").write("\n".join(L) + "\n")
    plt = mpl()
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for k, m in enumerate(["cumulative_reward", "learning_gain", "prereq_violation_rate", "frustration_rate",
                           "mastery_reach_rate", "retention_ratio", "forgetting_events", "revision_frequency"]):
        x = ax.flat[k]
        names = [c[0].split(" ")[0] for c in conds]
        x.bar(range(len(conds)), [js[c[0]][m]["mean"] for c in conds], yerr=[js[c[0]][m]["ci95"] for c in conds], capsize=3,
              color=["C0", "C3", "C0", "C2", "C4", "C5"])
        x.set_xticks(range(len(conds))); x.set_xticklabels(names); x.set_title(m)
    fig.suptitle("Ablations (A1 masked, A2 no mask; C1 normal, C2 no forgetting, C3/C4 cross-evaluation)")
    fig.tight_layout(); fig.savefig(f"{OUT}/ablation_comparison.png", dpi=120); plt.close(fig)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
