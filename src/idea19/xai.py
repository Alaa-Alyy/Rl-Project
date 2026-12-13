"""Member 6: XAI Engine for Idea 19 Tabular Q-Tables (Counterfactual + Rule-Based + Supporting)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from .env import DIFFICULTIES, LEVELS, TOPICS, action_label, decode_action, decode_state


def explain_tabular_decision(
    state_id: int,
    Q: np.ndarray,
    N: Optional[np.ndarray] = None,
    pi_star: Optional[np.ndarray] = None,
    action_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Produce counterfactual, rule-based, Q-margin, and visit-count explanations."""
    q_row = np.asarray(Q[state_id], dtype=float)
    order = np.argsort(-q_row)
    best_a = int(order[0]) if action_id is None else int(action_id)
    runner_up = int(order[1]) if int(order[0]) == best_a else int(order[0])

    q_best = float(q_row[best_a])
    q_second = float(q_row[runner_up])
    margin = q_best - q_second

    visits = int(N[state_id, best_a]) if N is not None else None
    if visits is None:
        confidence = "Exact (DP)"
    elif visits >= 25:
        confidence = f"High (N={visits})"
    elif visits >= 5:
        confidence = f"Medium (N={visits})"
    else:
        confidence = f"Low (N={visits})"

    levels = decode_state(state_id)
    topic_idx, diff_idx = decode_action(best_a)
    cur_lv = levels[topic_idx]
    prereq_ok = (topic_idx == 0) or (levels[topic_idx - 1] >= 1)

    # Rule-based explanation (university-aligned XAI method #1)
    if state_id == 80:
        rule_reason = "All 4 topics are at High mastery; tutoring session complete."
    elif not prereq_ok:
        rule_reason = (
            f"Prerequisite '{TOPICS[topic_idx - 1]}' is still Low; "
            f"recommending {action_label(best_a)} is exploratory or sub-optimal."
        )
    else:
        unmastered = [i for i, lv in enumerate(levels) if lv < 2]
        weakest_unlocked = min(unmastered, key=lambda i: levels[i]) if unmastered else topic_idx
        match_str = "matches" if diff_idx == cur_lv else "challenges"
        if topic_idx == weakest_unlocked:
            rule_reason = (
                f"{TOPICS[topic_idx]} is your weakest unlocked topic (level: {LEVELS[cur_lv]}), "
                f"and {DIFFICULTIES[diff_idx]} {match_str} your current level."
            )
        else:
            rule_reason = (
                f"{TOPICS[topic_idx]} has prerequisites satisfied (level: {LEVELS[cur_lv]}), "
                f"and {DIFFICULTIES[diff_idx]} {match_str} your current mastery."
            )

    # Counterfactual explanation (university-aligned XAI method #2)
    counterfactual_reason = (
        f"If we had recommended '{action_label(runner_up)}' instead of '{action_label(best_a)}', "
        f"expected return would change by {-margin:+.3f} (Q={q_second:.3f} vs {q_best:.3f})."
    )

    faithful = (best_a == int(pi_star[state_id])) if pi_star is not None else None

    return {
        "state_id": int(state_id),
        "levels": {TOPICS[i]: LEVELS[levels[i]] for i in range(4)},
        "action_id": best_a,
        "action_label": action_label(best_a),
        "runner_up_label": action_label(runner_up),
        "q_value": q_best,
        "q_margin": float(margin),
        "visit_count": visits,
        "confidence": confidence,
        "rule_based_explanation": rule_reason,
        "counterfactual_explanation": counterfactual_reason,
        "faithful_to_dp": faithful,
    }


def policy_heatmap_rows(Q: np.ndarray) -> List[Dict[str, Any]]:
    """Return per-state recommended topic and difficulty for global policy visualization."""
    rows: List[Dict[str, Any]] = []
    for s in range(Q.shape[0] - 1):
        levels = decode_state(s)
        best_a = int(np.argmax(Q[s]))
        t, d = decode_action(best_a)
        rows.append({
            "State": s,
            "Variables": LEVELS[levels[0]],
            "Loops": LEVELS[levels[1]],
            "Functions": LEVELS[levels[2]],
            "Recursion": LEVELS[levels[3]],
            "Recommended Topic": TOPICS[t],
            "Difficulty": DIFFICULTIES[d],
            "Best Q": round(float(Q[s, best_a]), 3),
        })
    return rows
