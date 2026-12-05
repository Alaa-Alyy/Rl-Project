"""Member 1 environment-validation experiments (TEST population, unseen seeds).

Produces results/*.csv|json and figures/*.png:
  E1 learning progress per Phase One profile           (fig_learning_curves.png)
  E2 effect of activity / difficulty on learning gain    (fig_difficulty_effect.png)
  E3 forgetting over idle time per profile               (fig_forgetting.png)
  E4 prerequisite masking: valid actions, violations     (fig_masking.png)
  E5 hidden assessment vs practice performance            (fig_assessment_vs_practice.png)
  E6 reward-hacking probes vs sensible tutor             (fig_reward_hacking.png)
  E7 empirical vs exact transition probabilities (243-state env, LLN) (fig_lln_transitions.png)
  E8 diagnostic optimal policy of the 243-state env per profile       (fig_tabular_policy.png)
  E9 knowledge-tracer estimate vs hidden truth           (fig_tracer_accuracy.png)

The probe policies are diagnostics only (experiments/probe_policies.py); the
diagnostic value iteration in E8 is NOT Member 2's official DP module.

Run:  python -m experiments.validate_environment [--n 200]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.environment import MainLearningEnv, StudentEnv, student_seeds, load_population_params, plot_prerequisite_graph  # noqa
from src.environment import MAIN_CURRICULUM, TABULAR_CURRICULUM  # noqa: E402
from src.environment.encoding import ACTIVITIES, DIFFICULTIES, LEVEL_NAMES, LESSON, EASY, HARD, REVISION  # noqa: E402
from src.environment.student_model import StudentSimulator, sample_student  # noqa: E402
from src.environment.profiles import make_main_profile, PHASE_ONE_PROFILES, TABULAR_PROFILES  # noqa: E402
from experiments.probe_policies import POLICIES, HACKING_PROBES, run_episode, mean_ci  # noqa: E402

RES = ROOT / "results/m1"
FIG = ROOT / "results/m1/figures"
COLORS = {"fast": "#2a9d8f", "slow": "#e76f51", "forgetful": "#8e7dbe", "careless": "#e9c46a",
          "average": "#577590", "slow_forgetful": "#e76f51"}


def ci_band(ax, x, arr, label, color):
    m = arr.mean(0)
    h = 1.96 * arr.std(0, ddof=1) / np.sqrt(arr.shape[0])
    ax.plot(x, m, label=label, color=color)
    ax.fill_between(x, m - h, m + h, color=color, alpha=0.2)


def e1_learning_curves(n):
    env = MainLearningEnv()
    seeds = student_seeds("test", n)
    rows, curves = [], {}
    for prof in PHASE_ONE_PROFILES:
        traj = []
        for s in seeds:
            r = run_episode(env, POLICIES["zpd_tutor"], s, profile=prof, record=True)
            traj.append([t["true_mean"] for t in r["trace"]])
            rows.append({k: v for k, v in r.items() if k != "trace"} | {"profile": prof})
        curves[prof] = np.array(traj)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "e1_learning_by_profile.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for prof, arr in curves.items():
        ci_band(ax, np.arange(1, arr.shape[1] + 1), arr, prof, COLORS[prof])
    ax.set(title=f"E1 True mastery by profile ({n} test students/profile)",
           xlabel="learning step", ylabel="mean true mastery over 20 topics")
    ax.legend(title="profile (mean ± 95% CI)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_curves.png", dpi=150)
    plt.close(fig)
    summ = {}
    for p, g in df.groupby("profile"):
        summ[p] = {k: mean_ci(g[k]) for k in ("true_gain", "normalized_gain", "topics_mastered", "frustration_rate")}
    return summ


def e2_difficulty_effect(reps=3000):
    pop = load_population_params()
    params = sample_student(make_main_profile("average", pop), 20, np.random.default_rng(0), randomize=False)
    levels = np.linspace(0.05, 0.95, 10)
    topic = 7  # Exponents (20-topic mathematics curriculum)
    rows = []
    for m in levels:
        for act in range(4):
            rng = np.random.default_rng(int(m * 1000) + act)
            gains, succ = [], []
            for _ in range(reps):
                sim = StudentSimulator(params, MAIN_CURRICULUM.difficulties(),
                                       [t.prerequisites for t in MAIN_CURRICULUM.topics],
                                       float(pop.get("difficulty_scale", 1.0)), forgetting=False)
                sim.mastery[:] = 0.9
                sim.mastery[topic] = m
                sim.peak[topic] = min(1.0, m + 0.2)
                out = sim.step(topic, act, rng)
                gains.append(out.mastery_after - out.mastery_before)
                succ.append(np.nan if out.p_success is None else out.p_success)
            rows.append({"mastery": m, "activity": ACTIVITIES[act], "mean_gain": float(np.mean(gains)),
                         "ci": float(1.96 * np.std(gains, ddof=1) / np.sqrt(reps)),
                         "p_success": float(np.nanmean(succ)) if act != LESSON else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "e2_difficulty_effect.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for act in ACTIVITIES:
        d = df[df.activity == act]
        axes[0].errorbar(d.mastery, d.mean_gain, yerr=d.ci, marker="o", capsize=2, label=act)
        if act != "Lesson":
            axes[1].plot(d.mastery, d.p_success, marker="o", label=act)
    axes[0].set(title="E2 Expected one-step mastery gain on 'Exponents'", xlabel="current true mastery",
                ylabel="E[Δ mastery] (± 95% CI)")
    axes[1].axhspan(0.4, 0.85, color="green", alpha=0.1, label="challenge band [0.40, 0.85]")
    axes[1].set(title="E2 True success probability (IRT)", xlabel="current true mastery", ylabel="P(correct)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Average-profile student, prerequisites mastered")
    fig.tight_layout()
    fig.savefig(FIG / "fig_difficulty_effect.png", dpi=150)
    plt.close(fig)
    best = df.loc[df.groupby("mastery").mean_gain.idxmax(), ["mastery", "activity"]]
    return {f"{r.mastery:.2f}": r.activity for r in best.itertuples()}


def e3_forgetting(n=200, idle=50):
    pop = load_population_params()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    out = {}
    rows = []
    for prof in PHASE_ONE_PROFILES:
        rng = np.random.default_rng(1)
        traj = []
        for i in range(n):
            params = sample_student(make_main_profile(prof, pop), 20, rng)
            sim = StudentSimulator(params, MAIN_CURRICULUM.difficulties(),
                                   [t.prerequisites for t in MAIN_CURRICULUM.topics], float(pop.get("difficulty_scale", 1.0)))
            sim.mastery[0] = 0.9
            sim.peak[0] = 0.9
            sim.step(0, EASY, rng)                       # practise once at t=0
            start = sim.mastery[0]
            row = [start]
            for _ in range(idle):
                sim.step(1, LESSON, rng)                  # study something else
                row.append(sim.mastery[0])
            traj.append(np.array(row) / start)
        arr = np.array(traj)
        ci_band(ax, np.arange(idle + 1), arr, prof, COLORS[prof])
        out[prof] = mean_ci(arr[:, -1])
        rows += [{"profile": prof, "idle_steps": t, "retained_mean": float(arr[:, t].mean())} for t in range(idle + 1)]
    pd.DataFrame(rows).to_csv(RES / "e3_forgetting.csv", index=False)
    ax.set(title=f"E3 Retention of a practised topic while idle ({n} students/profile)",
           xlabel="steps since last practice", ylabel="mastery / mastery after practice")
    ax.legend(title="profile (mean ± 95% CI)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_forgetting.png", dpi=150)
    plt.close(fig)
    return {k: {"retained_after_50_steps": v} for k, v in out.items()}


def e4_masking(n):
    env = MainLearningEnv()
    seeds = student_seeds("test", n)
    valid = []
    for s in seeds:
        r = run_episode(env, POLICIES["zpd_tutor"], s, record=True)
        valid.append([t["valid_actions"] for t in r["trace"]])
    valid = np.array(valid)
    rates = {p: [run_episode(env, POLICIES[p], s)["violation_rate"] for s in seeds]
             for p in ("random_valid", "random_unmasked", "prereq_skipper")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ci_band(axes[0], np.arange(1, valid.shape[1] + 1), valid, "zpd tutor", "#577590")
    axes[0].set(title="E4 Valid actions (of 80) as prerequisites unlock", xlabel="step", ylabel="valid actions")
    m = [mean_ci(v) for v in rates.values()]
    axes[1].bar(list(rates), [x[0] for x in m], yerr=[x[1] for x in m], capsize=4, color=["#2a9d8f", "#e76f51", "#e9c46a"])
    axes[1].set(title="E4 Prerequisite-violation rate per step", ylabel="fraction of steps (± 95% CI)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig_masking.png", dpi=150)
    plt.close(fig)
    return {"valid_actions_step1": float(valid[:, 0].mean()), "valid_actions_step60": float(valid[:, -1].mean()),
            "violation_rate": {k: v[0] for k, v in zip(rates, m)}}


def e5_e6_policies(n):
    env = MainLearningEnv()
    seeds = student_seeds("test", n)
    rows = []
    for name, pol in POLICIES.items():
        for s in seeds:
            rows.append(run_episode(env, pol, s) | {"policy": name, "seed": s})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "e5_e6_policy_probes_test.csv", index=False)
    agg = df.groupby("policy").agg(**{k: (k, "mean") for k in ("return", "true_gain", "practice_accuracy",
                                                               "violation_rate", "frustration_rate")})
    order = agg.sort_values("return").index
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for p in order:
        g = df[df.policy == p]
        ax.scatter(g.practice_accuracy.mean(), g.true_gain.mean(), s=60,
                   color="#e76f51" if p in HACKING_PROBES else "#2a9d8f")
        ax.annotate(p, (g.practice_accuracy.mean(), g.true_gain.mean()), fontsize=8, xytext=(4, 3),
                    textcoords="offset points")
    ax.set(title="E5 Practice accuracy is not learning (hidden assessment)",
           xlabel="practice accuracy (what an easy-question farmer maximises)",
           ylabel="true mastery gain over the episode")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_assessment_vs_practice.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    m = [mean_ci(df[df.policy == p]["return"]) for p in order]
    ax.barh(list(order), [x[0] for x in m], xerr=[x[1] for x in m], capsize=3,
            color=["#e76f51" if p in HACKING_PROBES else "#2a9d8f" for p in order])
    ax.set(title=f"E6 Episode return per probe policy ({n} unseen test students)",
           xlabel="undiscounted return (mean ± 95% CI); red = reward-hacking probe")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIG / "fig_reward_hacking.png", dpi=150)
    plt.close(fig)
    paired = {}
    paired_frame = df.pivot(index="seed", columns="policy", values="return")
    gain_frame = df.pivot(index="seed", columns="policy", values="true_gain")
    for metric, frame in (("return", paired_frame), ("true_gain", gain_frame)):
        diff = frame["random_valid"] - frame["zpd_tutor"]
        paired[metric] = {
            "mean_random_valid_minus_tutor": float(diff.mean()),
            "ci95_half_width": float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff))),
            "n_paired_seeds": int(len(diff)),
        }
    output = {p: {k: float(v) for k, v in r.items()} for p, r in agg.iterrows()}
    output["paired_random_valid_minus_tutor"] = paired
    return output


def e7_lln(n=50_000):
    env = StudentEnv("slow_forgetful")
    P, R = env.get_model()
    s, a = env.encode_state([2, 1, 1, 0, 0]), env.encode_action(2, 1)
    counts = np.zeros(env.n_states)
    rsum = 0.0
    env.reset(seed=2024)
    for _ in range(n):
        env.reset(state=s)
        s2, r, _, _ = env.step(a)
        counts[s2] += 1
        rsum += r
    idx = np.flatnonzero(P[s, a] > 0)
    emp = counts[idx] / n
    se = np.sqrt(P[s, a, idx] * (1 - P[s, a, idx]) / n)
    pd.DataFrame({"next_state": idx, "description": [env.describe_state(i) for i in idx], "P_exact": P[s, a, idx],
                  "empirical": emp, "se": se, "z": (emp - P[s, a, idx]) / se}).to_csv(RES / "e7_lln_check.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(idx))
    ax.bar(x - 0.2, P[s, a, idx], 0.4, label="exact P(s'|s,a) from get_model()")
    ax.bar(x + 0.2, emp, 0.4, yerr=1.96 * se, capsize=3, label=f"empirical from step() (n={n}, ±95% CI)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in idx])
    ax.set(title=f"E7 LLN check: s={env.describe_state(s)}, a={env.describe_action(a)}",
           xlabel="next state id", ylabel="probability")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_lln_transitions.png", dpi=150)
    plt.close(fig)
    exp_r = float((P[s, a] * R[s, a]).sum())
    return {"max_abs_z": float(np.abs((emp - P[s, a, idx]) / se).max()), "n_samples": n,
            "empirical_mean_reward": rsum / n, "exact_expected_reward": exp_r}


def value_iteration(P, R, gamma=0.95, tol=1e-10):
    r = np.einsum("ijk,ijk->ij", P, R)
    V = np.zeros(P.shape[0])
    while True:
        Q = r + gamma * P @ V
        if np.abs(Q.max(1) - V).max() < tol:
            return Q.max(1), Q
        V = Q.max(1)


def e8_tabular_policy():
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2))
    out = {}
    for ax, prof in zip(axes, TABULAR_PROFILES):
        env = StudentEnv(prof)
        V, Q = value_iteration(*env.get_model())
        pi = Q.argmax(1)
        split = env.n_topics // 2
        n_levels = env.n_levels
        n_rows = n_levels ** split
        n_cols = n_levels ** (env.n_topics - split)
        row_labels = ["".join(LEVEL_NAMES[x][0] for x in env.decode_state(s)[:split])
                      for s in range(n_rows)]
        column_labels = ["".join(LEVEL_NAMES[x][0] for x in env.decode_state(
            s * n_rows) [split:]) for s in range(n_cols)]
        topic_labels = [f"{i}: {name[:14]}" for i, name in enumerate(env.curriculum.names)]
        grid = np.full((n_rows, n_cols), np.nan)
        for s in range(env.n_states):
            levels = env.decode_state(s)
            if s == env.terminal_state:
                continue
            row = sum(levels[i] * n_levels ** (split - 1 - i) for i in range(split))
            col = sum(levels[i] * n_levels ** (env.n_topics - 1 - i)
                      for i in range(split, env.n_topics))
            grid[row, col] = env.decode_action(pi[s])[0]
            diff = env.decode_action(pi[s])[1]
            ax.text(col, row, DIFFICULTIES[diff][0], ha="center", va="center", fontsize=5, color="w")
        im = ax.imshow(grid, cmap="tab10", vmin=-0.5, vmax=env.n_topics - 0.5, aspect="auto")
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(column_labels, rotation=90, fontsize=5)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(row_labels, fontsize=7)
        ax.set(title=f"{prof}: V*(start)={V[env.initial_state]:.1f}",
               xlabel=f"Levels of topics {split}–{env.n_topics - 1}",
               ylabel=f"Levels of topics 0–{split - 1}")
        d = np.bincount([env.decode_action(a)[1] for s, a in enumerate(pi)
                         if s != env.terminal_state], minlength=3)
        out[prof] = {"V_start": float(V[env.initial_state]),
                     "difficulty_counts": dict(zip(DIFFICULTIES, d.tolist()))}
    cb = fig.colorbar(im, ax=axes, ticks=range(env.n_topics), shrink=0.8)
    cb.ax.set_yticklabels(topic_labels)
    fig.suptitle("E8 Diagnostic optimal policy across all 243 StudentEnv states "
                 "(colour = selected topic, letter = difficulty)")
    fig.savefig(FIG / "fig_tabular_policy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def e9_tracer(n):
    """Evaluate validation-selected prior on the original tutor E9 protocol.

    A secondary fixed-action paired diagnostic separates estimation changes
    from policy changes. Both arms reuse the same independent test student seeds.
    """
    env = MainLearningEnv()
    selected_prior = float(env.cfg.tracer_initial_mastery_prior)
    rows = []
    for protocol in ("zpd_tutor", "fixed_exogenous"):
        for prior_name, prior in (("legacy_zero", 0.0), ("validation_selected", selected_prior)):
            for seed in student_seeds("test", n):
                obs, info = env.reset(seed=seed)
                for k in range(env.n_topics):
                    env.tracer.belief[k] = env.tracer._point_mass(prior)
                env.tracer._refresh()
                rng = np.random.default_rng(seed + 7_777_777)
                order = env.curriculum.topological_order()
                for t in range(env.horizon):
                    if protocol == "zpd_tutor":
                        action = POLICIES["zpd_tutor"](env, info, rng)
                    else:
                        topic = order[t % env.n_topics]
                        activity = (t // env.n_topics) % 4
                        action = topic * 4 + activity
                    obs, reward, term, trunc, info = env.step(action)
                    if term or trunc:
                        break
                for topic, (estimate, truth) in enumerate(zip(env.tracer.p, env.student.mastery)):
                    rows.append({"seed": seed, "topic": topic, "protocol": protocol,
                                 "prior_arm": prior_name, "prior": prior,
                                 "estimate": float(estimate), "true_mastery": float(truth)})
    frame = pd.DataFrame(rows)
    frame.to_csv(RES / "e9_tracer_test.csv", index=False)
    def metrics(sub):
        e = sub.estimate.to_numpy(); t = sub.true_mastery.to_numpy()
        return {"mae": float(np.abs(e - t).mean()), "corr": float(np.corrcoef(e, t)[0, 1])}
    results = {protocol: {arm: metrics(frame[(frame.protocol == protocol) & (frame.prior_arm == arm)])
                          for arm in ("legacy_zero", "validation_selected")}
               for protocol in ("zpd_tutor", "fixed_exogenous")}
    selected = frame[(frame.protocol == "zpd_tutor") & (frame.prior_arm == "validation_selected")]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(selected.true_mastery, selected.estimate, s=4, alpha=0.3)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect estimate")
    ax.set(title="E9 Knowledge-tracer estimate vs hidden truth\n(original tutor protocol; test set)",
           xlabel="hidden true mastery", ylabel="observable estimate p̂")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(FIG / "fig_tracer_accuracy.png", dpi=150); plt.close(fig)
    return {"test_students": int(n), "selected_initial_prior": selected_prior,
            "selection_split": "validation", "evaluation_split": "independent test",
            "primary_e9_policy": "zpd_tutor", "results": results}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="test students per experiment")
    args = ap.parse_args(argv)
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    plot_prerequisite_graph(MAIN_CURRICULUM, str(FIG / "fig_prerequisite_dag_20.png"))
    plot_prerequisite_graph(TABULAR_CURRICULUM, str(FIG / "fig_prerequisite_dag_5.png"))
    plt.close("all")
    pop = load_population_params()
    summary = {"population_params_source": pop.get("source"), "n_test_students": args.n}
    for name, fn in [("E1_learning", lambda: e1_learning_curves(args.n)), ("E2_difficulty", e2_difficulty_effect),
                     ("E3_forgetting", e3_forgetting), ("E4_masking", lambda: e4_masking(args.n)),
                     ("E5_E6_probes", lambda: e5_e6_policies(args.n)), ("E7_lln", e7_lln),
                     ("E8_tabular_policy", e8_tabular_policy), ("E9_tracer", lambda: e9_tracer(args.n))]:
        summary[name] = fn()
        print("done", name, flush=True)
    with open(RES / "validation_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
