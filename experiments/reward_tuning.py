"""Reward-weight tuning and sensitivity on the VALIDATION population (Phase One).

Idea: student dynamics do not depend on the reward weights, so each probe
policy is simulated ONCE per validation student and the raw (unweighted)
component sums are logged. The (discounted) return of any weight vector is
then an exact linear combination of those sums.

Selection criterion for a weight vector w, over all nine policies:
    1. alignment = Spearman rank correlation between mean discounted return
       and mean TRUE learning gain (hidden truth);
    2. designated exploit margin = tutor minus the strongest hand-coded exploit
       probe. This diagnostic does NOT classify random-valid as hacking.
Configurations with positive exploit margin are eligible; maximum alignment
is selected, then the strongest exploit margin. Random-valid is reported as a
legitimate baseline and is not forced below the tutor.

Also produces the TABULAR reward check: across a grid of tabular reward
values, is the DP-optimal policy non-trivial (not always Medium) and free of
loops (expected steps to completion finite)?

Run:  python -m experiments.reward_tuning
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.environment import MainLearningEnv, StudentEnv, student_seeds  # noqa: E402
from experiments.probe_policies import POLICIES, HACKING_PROBES, run_episode  # noqa: E402
from src.environment.config import TabularRewardConfig  # noqa: E402

RESULTS = ROOT / "results/m1"
FIGURES = ROOT / "results/m1/figures"
COMP = ("delta_mastery", "mastery_bonus", "time_cost", "challenge_violation", "prereq_violation")
SIGN = np.array([1.0, 1.0, -1.0, -1.0, -1.0])


def simulate_validation(n_students: int = 200) -> pd.DataFrame:
    env = MainLearningEnv()
    rows = []
    for name, pol in POLICIES.items():
        for s in student_seeds("validation", n_students):
            r = run_episode(env, pol, s)
            r["policy"] = name
            r["seed"] = s
            rows.append(r)
    return pd.DataFrame(rows)


def spearman(x, y) -> float:
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def evaluate_weights(df: pd.DataFrame, w) -> dict:
    X = df[[f"draw_{c}" for c in COMP]].to_numpy()
    ret = X @ (SIGN * np.asarray(w))
    tmp = df[["policy", "true_gain"]].assign(ret=ret)
    g = tmp.groupby("policy").mean()
    hack = g.loc[list(HACKING_PROBES), "ret"].max()
    margin = (g.loc["zpd_tutor", "ret"] - hack) / max(1e-9, tmp["ret"].std())
    return {"alignment": spearman(g["ret"], g["true_gain"]), "hacking_margin": float(margin),
            "tutor_minus_random_valid": float(g.loc["zpd_tutor", "ret"] - g.loc["random_valid", "ret"]),
            "random_valid_true_gain_minus_tutor": float(g.loc["random_valid", "true_gain"] - g.loc["zpd_tutor", "true_gain"]),
            **{f"ret_{p}": float(v) for p, v in g["ret"].items()}}


def build_tabular_transition_features(env: StudentEnv):
    """Build reward-independent transition and reward-component matrices once.

    StudentEnv transition probabilities do not change across reward-weight
    candidates. Reusing them avoids rebuilding the 243×15×243 model for every
    grid point. Component tensors retain the exact conditional expectations
    required to reconstruct R(s,a,s') for each tabular reward configuration.
    """
    shape = (env.n_states, env.n_actions, env.n_states)
    P = np.zeros(shape)
    gained = np.zeros(shape)
    lost = np.zeros(shape)
    mismatch = np.zeros(shape)
    prereq = np.zeros(shape)
    completion = np.zeros(shape)
    for state in range(env.n_states):
        for action in range(env.n_actions):
            for outcome in env._enumerate_outcomes(state, action):
                nxt = outcome.next_state
                prob = outcome.prob
                P[state, action, nxt] += prob
                gained[state, action, nxt] += prob * outcome.levels_gained
                lost[state, action, nxt] += prob * outcome.levels_lost
                mismatch[state, action, nxt] += prob * float(outcome.mismatch)
                prereq[state, action, nxt] += prob * float(outcome.prereq_violation)
                completion[state, action, nxt] += prob * float(nxt == env.terminal_state)
    rows, actions, next_states = np.nonzero(P)
    flat_rows = rows * env.n_actions + actions
    P_flat = csr_matrix((P[rows, actions, next_states], (flat_rows, next_states)),
                        shape=(env.n_states * env.n_actions, env.n_states))
    features = {
        "gain": gained.sum(axis=2), "loss": lost.sum(axis=2),
        "step": P.sum(axis=2), "mismatch": mismatch.sum(axis=2),
        "prereq": prereq.sum(axis=2), "completion": completion.sum(axis=2),
    }
    return P, P_flat, features


def tabular_value_iteration(env: StudentEnv, P_flat, expected_reward, gamma=0.95, tol=1e-10):
    """Sparse Bellman updates over the exact transition rows exported by env."""
    V = np.zeros(env.n_states)
    for _ in range(3000):
        Q = expected_reward + gamma * (P_flat @ V).reshape(env.n_states, env.n_actions)
        V2 = Q.max(axis=1)
        if np.max(np.abs(V2 - V)) < tol:
            return V2, Q
        V = V2
    raise RuntimeError("tabular reward tuning value iteration did not converge")


def main(n_students: int = 200):
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    df = simulate_validation(n_students)
    df.drop(columns=[c for c in df.columns if c == "trace"]).to_csv(RESULTS / "reward_tuning_validation_episodes.csv",
                                                                     index=False)
    grid = {"alpha": [5, 10, 20], "beta": [0.5, 1, 2], "lam": [0.15, 0.3, 0.6], "delta": [0.25, 0.5, 1.0],
            "eta": [1, 2, 4]}
    rows = []
    for combo in itertools.product(*grid.values()):
        rows.append({**dict(zip(grid, combo)), **evaluate_weights(df, combo)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "reward_weight_grid.csv", index=False)
    ok = table[(table.hacking_margin > 0)]
    best_align = ok.alignment.max()
    chosen = ok[ok.alignment >= best_align - 1e-9].sort_values("hacking_margin", ascending=False).iloc[0]

    # one-at-a-time sensitivity around the chosen point
    base = {k: float(chosen[k]) for k in grid}
    sens = []
    for k in grid:
        for mult in (0, 0.25, 0.5, 1, 2, 4):
            w = dict(base)
            w[k] = base[k] * mult
            sens.append({"weight": k, "multiplier": mult, "value": w[k],
                         **evaluate_weights(df, [w[c] for c in grid])})
    sens = pd.DataFrame(sens)
    sens.to_csv(RESULTS / "reward_sensitivity.csv", index=False)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for k in grid:
        d = sens[sens.weight == k]
        axes[0].plot(d.multiplier, d.alignment, marker="o", label=k)
        axes[1].plot(d.multiplier, d.hacking_margin, marker="o", label=k)
    axes[0].set(xscale="symlog", title="Reward-learning alignment (Spearman, 9 probe policies)",
                xlabel="weight multiplier (others fixed at chosen value)", ylabel="rank correlation")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set(xscale="symlog", title="Hacking margin (tutor minus best hacking probe, in SDs)",
                xlabel="weight multiplier", ylabel="margin (>0 = no probe beats tutor)")
    for ax in axes:
        ax.legend(title="weight")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Reward sensitivity on {n_students} validation students per policy")
    fig.tight_layout()
    fig.savefig(FIGURES / "reward_sensitivity.png", dpi=150)

    # tabular reward check
    tab = []
    # Materialize once because this grid is evaluated for each student profile.
    reward_grid = list(itertools.product([3, 5, 8], [0, 1, 2, 4], [0.5, 1, 2], [0, 20]))
    for prof in ("fast", "average", "slow_forgetful"):
        env = StudentEnv(prof)
        P, P_flat, features = build_tabular_transition_features(env)
        transient = np.flatnonzero(np.arange(env.n_states) != env.terminal_state)
        for gain, mis, step, comp in reward_grid:
            rw = {"level_gain": gain, "level_loss": gain, "step_cost": step,
                  "mismatch": mis, "completion": comp, "prereq": env.cfg.reward.prereq}
            cfg = TabularRewardConfig(**rw)
            reward_tensor = (
                features["gain"][:, :, None] * cfg.level_gain
                - features["loss"][:, :, None] * cfg.level_loss
                - features["step"][:, :, None] * cfg.step_cost
                - features["mismatch"][:, :, None] * cfg.mismatch
                - features["prereq"][:, :, None] * cfg.prereq
                + features["completion"][:, :, None] * cfg.completion
            )
            # The features above sum probability-weighted event counts over s'.
            expected_reward = reward_tensor.sum(axis=2)
            V, Q = tabular_value_iteration(env, P_flat, expected_reward)
            pi = Q.argmax(1)
            diffs = np.bincount([env.decode_action(a)[1] for s, a in enumerate(pi)
                                 if s != env.terminal_state], minlength=3)
            Ppi = P[np.arange(env.n_states), pi]
            Q_transient = Ppi[np.ix_(transient, transient)]
            steps_to_absorb = np.linalg.solve(np.eye(len(transient)) - Q_transient,
                                              np.ones(len(transient)))
            start_index = int(np.flatnonzero(transient == env.initial_state)[0])
            steps = steps_to_absorb[start_index]
            tab.append({"level_gain": gain, "mismatch": mis, "step_cost": step, "completion": comp, "profile": prof,
                        "n_easy": int(diffs[0]), "n_medium": int(diffs[1]), "n_hard": int(diffs[2]),
                        "always_medium": bool(diffs[0] == 0 and diffs[2] == 0),
                        "expected_steps_to_mastery": float(steps), "V0": float(V[env.initial_state])})
        print(f"done tabular reward grid for {prof}", flush=True)
    tab = pd.DataFrame(tab)
    tab.to_csv(RESULTS / "tabular_reward_grid.csv", index=False)

    summary = {
        "validation_students_per_policy": n_students,
        "selection_rule": "max Spearman alignment across all nine policies, then max positive margin over designated hand-coded exploit probes; random-valid is a legitimate baseline, not an exploit constraint",
        "chosen_weights": base, "chosen_alignment": float(chosen.alignment),
        "chosen_hacking_margin": float(chosen.hacking_margin),
        "configs_with_positive_margin": int(len(ok)), "configs_total": int(len(table)),
        "chosen_policy_returns": {c[4:]: float(chosen[c]) for c in chosen.index if c.startswith("ret_")},
        "tutor_minus_random_valid_discounted_return": float(chosen["tutor_minus_random_valid"]),
        "random_valid_true_gain_minus_tutor": float(chosen["random_valid_true_gain_minus_tutor"]),
        "tabular_default_always_medium": tab[(tab.level_gain == 5) & (tab.mismatch == 2) & (tab.step_cost == 1)
                                            & (tab.completion == 20)][["profile", "always_medium", "n_easy",
                                                                       "n_medium", "n_hard",
                                                                       "expected_steps_to_mastery"]
                                                                      ].to_dict("records"),
        "tabular_configs_always_medium_fraction": float(tab.always_medium.mean()),
    }
    with open(RESULTS / "reward_tuning_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
