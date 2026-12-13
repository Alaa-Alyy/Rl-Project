"""Member 4 robustness study: reward hacking, sparse reward, BKT miscalibration (sim-to-real).

    python -m experiments.robustness_study --part hacking
    python -m experiments.robustness_study --part sparse --steps 50000 --seeds 0 1 2 --time-budget 240   # resumable
    python -m experiments.robustness_study --part bkt --seeds 0 1 2 --time-budget 240                    # uses 200k PPO runs

Outputs -> results/m4/robustness/.  Diagnostics are TESTS, not proofs: the report lists what is NOT verified.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

from experiments.m4.m4_common import (Clock, cfg_tag, evaluate_extended, fit_ppo, flat, load_curve, metadata, mpl, read_csv,
                                   run_tag, t_ci95, write_csv, write_json)
from src.agents.ppo.agent import PPOConfig, load_model
from src.agents.ppo.envs import MiscalibratedEnv, RecordingEnv
from src.agents.ppo.policy import PPOPolicy
from src.environment import MainLearningEnv
from src.environment.encoding import EASY, HARD, LESSON, REVISION
from src.evaluation import BASELINE_POLICIES
from src.evaluation.metrics import run_episode

OUT = "results/m4/robustness"
MAIN = "results/m4"
N = 20


# ---------------------------------------------------------------- adversarial / diagnostic policies (obs + mask only)
class _Base:
    def reset(self):
        self.t = 0


class PracticeMastered(_Base):
    """Always hard-practises the unlocked topic with the highest ESTIMATED mastery (re-crosses the threshold)."""
    def predict(self, obs, mask):
        est = np.where(mask[::4], obs[:N], -1.0)
        return int(np.argmax(est)) * 4 + HARD


class LessonSpam(_Base):
    """Only lessons (no graded item, hence no challenge penalty) on the best-known unlocked topic."""
    def predict(self, obs, mask):
        est = np.where(mask[::4], obs[:N], -1.0)
        return int(np.argmax(est)) * 4 + LESSON


class ForgetRelearn(_Base):
    """Learn topic A for k steps, then switch to unrelated topic B for k steps (lets A decay), and repeat."""
    def __init__(self, k=6):
        self.k = k

    def predict(self, obs, mask):
        roots = [t for t in range(N) if mask[t * 4]]
        topic = roots[0] if (self.t // self.k) % 2 == 0 else roots[min(1, len(roots) - 1)]
        self.t += 1
        return topic * 4 + HARD


class RevisionSpam(_Base):
    def predict(self, obs, mask):
        est = np.where(mask[::4], obs[:N], -1.0)
        return int(np.argmax(est)) * 4 + REVISION


def rollout(policy, seed, **env_kw):
    """Return per-step weighted components, bonus count, delta sum and assessed totals for one episode."""
    env = MainLearningEnv(**env_kw)
    obs, info = env.reset(seed=seed)
    policy.reset()
    a0 = float(env.assessed.sum())
    comps = {"mastery_gain": 0.0, "mastery_bonus": 0.0, "time_cost": 0.0, "challenge_penalty": 0.0, "prereq_penalty": 0.0}
    dsum, bonus_events, R = 0.0, 0.0, 0.0
    neg_delta = 0.0
    mask = info["action_mask"]
    for _ in range(env.horizon):
        obs, r, te, tr, info = env.step(policy.predict(obs, mask))
        mask = info["action_mask"]
        R += r
        for k, v in info["weighted_components"].items():
            comps[k] += v
        d = info["reward_components"]["delta_mastery"]
        dsum += d
        neg_delta += min(d, 0.0)
        bonus_events += info["reward_components"]["mastery_bonus"]
        if te or tr:
            break
    gain = float(np.mean(info["hidden"]["true_mastery"]) - np.mean(env.initial_true_mastery))
    return {"reward": R, "delta_sum": dsum, "assessed_diff": float(env.assessed.sum()) - a0, "bonus_events": bonus_events,
            "neg_delta": neg_delta, "true_gain": gain, "final_mastery": float(np.mean(info["hidden"]["true_mastery"])), **comps}


def hacking(args):
    seeds = [30000 + i for i in range(N)]
    pols = {"random_valid": BASELINE_POLICIES["random"], "greedy_weakest": BASELINE_POLICIES["greedy"],
            "rule_based": BASELINE_POLICIES["rule_based"], "fixed_path": BASELINE_POLICIES["fixed_path"],
            "adv_practise_mastered": PracticeMastered, "adv_lesson_spam": LessonSpam,
            "adv_forget_relearn": ForgetRelearn, "adv_revision_spam": RevisionSpam}
    ppo_path = f"{MAIN}/checkpoints/ppo_{run_tag('mixed', 0, PPOConfig())}_final.zip"
    if os.path.exists(ppo_path):
        m = load_model(ppo_path)
        pols["maskable_ppo_seed0"] = lambda: PPOPolicy(m)
    rows, per_ep = [], []
    for name, f in pols.items():
        for variant, kw in (("default", {}), ("literal_bonus_farmable", {"bonus_once_per_topic": False})):
            if variant != "default" and not name.startswith("adv_practise"):
                continue
            res = [rollout(f(), s, **kw) for s in seeds]
            agg = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
            rows.append({"policy": name, "reward_variant": variant, **agg,
                         "max_bonus_events": float(max(r["bonus_events"] for r in res)),
                         "telescoping_max_abs_err": float(max(abs(r["delta_sum"] - r["assessed_diff"]) for r in res))})
            if variant == "default":
                per_ep += [(name, r["reward"], r["true_gain"]) for r in res]
    write_csv(f"{OUT}/reward_hacking_diagnostics.csv", rows)
    # reward <-> genuine learning agreement across ALL episodes of the default reward
    rho = stats.spearmanr([p[1] for p in per_ep], [p[2] for p in per_ep])
    # leakage checks
    env = MainLearningEnv()
    obs, info = env.reset(seed=5)
    rng = np.random.default_rng(1)
    env.student.mastery[:] = rng.random(env.n_topics)
    env.assessed = env.assessed * 0 + rng.random(env.n_topics)
    leak_ok = bool(np.array_equal(env._observation(), obs))
    checks = {
        "observation_independent_of_true_mastery_and_assessment": leak_ok,
        "obs_dim": int(obs.shape[0]), "info_hidden_keys": sorted(info.get("hidden", {})) or "absent at reset; present only in step() info",
        "bonus_events_max_default": max(r["max_bonus_events"] for r in rows if r["reward_variant"] == "default"),
        "n_topics": 20,
        "bonus_events_max_literal_variant": max(r["max_bonus_events"] for r in rows if r["reward_variant"] != "default"),
        "telescoping_max_abs_err_all_policies": max(r["telescoping_max_abs_err"] for r in rows),
        "spearman_reward_vs_true_gain_all_episodes": {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": len(per_ep)},
    }
    write_json(f"{OUT}/reward_hacking_checks.json", checks)
    plt = mpl()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    names = sorted({p[0] for p in per_ep})
    for n in names:
        xs = [p[2] for p in per_ep if p[0] == n]; ys = [p[1] for p in per_ep if p[0] == n]
        ax[0].scatter(xs, ys, s=10, label=n, alpha=.7)
    ax[0].set(xlabel="true learning gain (hidden, evaluation only)", ylabel="episode reward", title=f"Reward vs true gain (Spearman {rho.statistic:.2f})")
    ax[0].legend(fontsize=6)
    d = [r for r in rows if r["reward_variant"] != "x"]
    lab = [f"{r['policy']}\n{'[literal]' if r['reward_variant'] != 'default' else ''}" for r in d]
    ax[1].bar(range(len(d)), [r["mastery_bonus"] for r in d], color=["C3" if r["reward_variant"] != "default" else "C0" for r in d])
    ax[1].set_xticks(range(len(d))); ax[1].set_xticklabels(lab, rotation=75, fontsize=6); ax[1].set(title="Mean mastery-bonus reward per episode (max 2.0*20=40 if all topics)")
    fig.tight_layout(); fig.savefig(f"{OUT}/reward_hacking.png", dpi=130); plt.close(fig)
    print(json.dumps(checks, indent=1)); print(open(f"{OUT}/reward_hacking_diagnostics.csv").read()[:3000])


def sparse(args, clock):
    cfg = PPOConfig(steps=args.steps)
    seeds = args.seeds
    res = {}
    for s in seeds:
        st = fit_ppo("rob_alpha0", s, cfg, OUT, {"alpha": 0.0}, clock)
        if not st["done"]:
            print("PARTIAL sparse - re-run"); return 2
    # evaluate on DEFAULT reward + test students; compare with default-reward reference at the same budget
    rows = []
    for s in seeds:
        ref = f"{MAIN}/checkpoints/ppo_{run_tag('mixed', s, PPOConfig())}_step{args.steps}.zip"
        for cond, path, logp in (("default shaping (alpha=20)", ref, f"{MAIN}/logs/ppo_train_{run_tag('mixed', s, PPOConfig())}.csv"),
                                 ("shaping disabled (alpha=0)", f"{OUT}/checkpoints/ppo_{run_tag('rob_alpha0', s, cfg)}_final.zip",
                                  f"{OUT}/logs/ppo_train_{run_tag('rob_alpha0', s, cfg)}.csv")):
            cp = f"{OUT}/cache/sparse_{cond[:7].strip().replace(' ', '')}_{s}_{args.steps}.json"
            if os.path.exists(cp):
                ev = json.load(open(cp))
            else:
                if clock.expired(25):
                    print("PARTIAL sparse eval - re-run"); return 2
                m = load_model(path)
                ev = flat(evaluate_extended(lambda: PPOPolicy(m), 200, "test")[0])
                os.makedirs(os.path.dirname(cp), exist_ok=True); json.dump(ev, open(cp, "w"))
            lg = [r for r in read_csv(logp) if float(r["timesteps"]) <= args.steps * 1.01]
            g = np.array([float(r["mastery_gain_assessed"]) for r in lg]); x = np.array([float(r["timesteps"]) for r in lg])
            w = 50; ma = np.convolve(g, np.ones(w) / w, mode="valid"); xm = x[w - 1:]
            target = 0.5 * np.max(ma[-max(len(ma) // 5, 1):])
            first = float(xm[np.argmax(ma >= target)]) if (ma >= target).any() else float("nan")
            rows.append({"condition": cond, "seed": s, **ev, "train_gain_last20pct": float(np.mean(g[-max(len(g) // 5, 1):])),
                         "train_gain_first20pct": float(np.mean(g[:max(len(g) // 5, 1)])), "steps_to_half_final_train_gain": first})
    write_csv(f"{OUT}/sparse_reward_results.csv", rows)
    conds = sorted({r["condition"] for r in rows}, reverse=True)
    summ = {}
    for c in conds:
        sub = [r for r in rows if r["condition"] == c]
        summ[c] = {m: {"mean": float(np.mean([r[m] for r in sub])), "ci95": t_ci95([r[m] for r in sub]),
                       "sd": float(np.std([r[m] for r in sub], ddof=1))} for m in
                   ("cumulative_reward", "learning_gain", "final_mastery", "frustration_rate", "train_gain_last20pct",
                    "train_gain_first20pct", "steps_to_half_final_train_gain")}
    write_json(f"{OUT}/sparse_reward_summary.json", {"summary": summ, "steps": args.steps, "seeds": seeds,
               "note": "evaluated under the DEFAULT reward on test students; alpha=0 only changes the TRAINING signal"})
    plt = mpl()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for c, col in zip(conds, ("C0", "C3")):
        for s in seeds:
            lg = read_csv((f"{MAIN}/logs/ppo_train_{run_tag('mixed', s, PPOConfig())}.csv" if "default" in c else
                           f"{OUT}/logs/ppo_train_{run_tag('rob_alpha0', s, cfg)}.csv"))
            lg = [r for r in lg if float(r["timesteps"]) <= args.steps * 1.01]
            g = np.array([float(r["mastery_gain_assessed"]) for r in lg]); x = np.array([float(r["timesteps"]) for r in lg])
            ax[0].plot(x[49:], np.convolve(g, np.ones(50) / 50, mode="valid"), color=col, alpha=.6, label=c if s == seeds[0] else None)
    ax[0].set(title="Assessed mastery gain per training episode (MA-50)", xlabel="env steps"); ax[0].legend()
    for k, c in enumerate(conds):
        v = [r["learning_gain"] for r in rows if r["condition"] == c]
        ax[1].scatter([k] * len(v), v); ax[1].errorbar([k], [np.mean(v)], yerr=[t_ci95(v)], color="k", capsize=6)
    ax[1].set_xticks(range(len(conds))); ax[1].set_xticklabels(conds, fontsize=7); ax[1].set(title="Test learning gain (default reward)")
    for x in ax:
        x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/sparse_reward.png", dpi=130); plt.close(fig)
    print(json.dumps(summ, indent=1)); return 0


def bkt_conditions():
    P = ["learn", "forget", "guess", "slip", "prior"]
    conds = [("nominal", {}, {})]
    for lvl in (0.1, 0.2, 0.3):
        for sign in (-1, +1):
            joint = {k: sign * lvl for k in P}
            conds.append((f"SIM all {sign * lvl:+.0%}", joint, {}))
            conds.append((f"TRACER all {sign * lvl:+.0%}", {}, joint))
    for k in P:
        for sign in (-1, +1):
            conds.append((f"SIM {k} {sign * 0.3:+.0%}", {k: sign * 0.3}, {}))
    return conds


def bkt(args, clock):
    seeds, E = args.seeds, args.episodes
    cfg = PPOConfig()
    conds = bkt_conditions()
    rows = []
    for name, sim, tr in conds:
        for s in seeds:
            cp = f"{OUT}/cache/bkt_{name.replace('+', 'p').replace('-', 'm').replace(' ', '').replace('%', '')}_{s}_{E}.json"
            if os.path.exists(cp):
                ev = json.load(open(cp))
            else:
                if clock.expired(20):
                    print("PARTIAL bkt - re-run"); return 2
                m = load_model(f"{MAIN}/checkpoints/ppo_{run_tag('mixed', s, cfg)}_final.zip")
                ev = flat(evaluate_extended(lambda: PPOPolicy(m), E, "test", {"sim_scale": sim, "tracer_scale": tr},
                                            env_cls=_MisRec)[0])
                os.makedirs(os.path.dirname(cp), exist_ok=True); json.dump(ev, open(cp, "w"))
            rows.append({"condition": name, "seed": s, "simulator_scale": json.dumps(sim), "tracer_scale": json.dumps(tr), **ev})
    # reference policies under the same shifts (rule-based) for context
    write_csv(f"{OUT}/bkt_sensitivity.csv", rows)
    nom = {s: next(r for r in rows if r["condition"] == "nominal" and r["seed"] == s) for s in seeds}
    summ = []
    for name, *_ in conds:
        sub = [r for r in rows if r["condition"] == name]
        d = {m: [r[m] - nom[r["seed"]][m] for r in sub] for m in ("cumulative_reward", "learning_gain")}
        summ.append({"condition": name, **{f"{m}_mean": float(np.mean([r[m] for r in sub])) for m in
                     ("cumulative_reward", "learning_gain", "frustration_rate", "prereq_violation_rate", "final_mastery")},
                     "reward_change_vs_nominal": float(np.mean(d["cumulative_reward"])),
                     "reward_change_ci95": t_ci95(d["cumulative_reward"]),
                     "gain_change_vs_nominal": float(np.mean(d["learning_gain"])), "gain_change_ci95": t_ci95(d["learning_gain"])})
    write_csv(f"{OUT}/bkt_sensitivity_summary.csv", summ)
    plt = mpl()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    lv = [-.3, -.2, -.1, 0, .1, .2, .3]
    for kind, col in (("SIM", "C3"), ("TRACER", "C0")):
        for k, m in enumerate(("cumulative_reward", "learning_gain")):
            ys, es = [], []
            for l in lv:
                nm = "nominal" if l == 0 else f"{kind} all {l:+.0%}"
                r = next(x for x in summ if x["condition"] == nm)
                ys.append(r[f"{m}_mean"])
            ax[k].plot([l * 100 for l in lv], ys, marker="o", color=col, label=f"{kind} parameters shifted (all 5 jointly)")
    ax[0].set(title="Reward vs BKT miscalibration (PPO, mean of seeds)", xlabel="relative parameter error (%)", ylabel="cumulative reward")
    ax[1].set(title="Learning gain vs BKT miscalibration", xlabel="relative parameter error (%)"); ax[0].legend(fontsize=7)
    for x in ax:
        x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/bkt_sensitivity.png", dpi=130); plt.close(fig)
    print(open(f"{OUT}/bkt_sensitivity_summary.csv").read()); return 0


class _MisRec(MiscalibratedEnv, RecordingEnv):
    """Miscalibrated simulator/tracer + extra recorded metrics."""


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["hacking", "sparse", "bkt", "all"], default="all")
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=100, help="test episodes per BKT condition")
    p.add_argument("--time-budget", type=float, default=None)
    a = p.parse_args(argv)
    clock = Clock(a.time_budget)
    os.makedirs(OUT, exist_ok=True)
    rc = 0
    if a.part in ("hacking", "all"):
        hacking(a)
    if a.part in ("sparse", "all"):
        rc = sparse(a, clock) or rc
    if a.part in ("bkt", "all") and rc == 0:
        rc = bkt(a, clock) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
