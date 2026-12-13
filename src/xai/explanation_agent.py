"""Natural-language explanations for actions selected by the multi-agent pipeline."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


class ExplanationAgent:
    """Explain the executed action using observable decision evidence."""

    def explain(
        self,
        action_description: str,
        alerts: Sequence[str] = (),
        *,
        recommended_action: int | None = None,
        executed_action: int | None = None,
        forced_revision: bool = False,
        q_head_explanation: Mapping[str, Any] | None = None,
        shap_explanation: Mapping[str, Any] | None = None,
        counterfactual_explanation: Mapping[str, Any] | None = None,
        deletion_test: Mapping[str, Any] | None = None,
    ) -> str:
        parts = [f"The executed learning activity is: {action_description}."]

        if forced_revision:
            parts.append(
                "The progress monitor overrode the policy recommendation "
                "and forced a revision activity."
            )
        elif (
            recommended_action is not None
            and executed_action is not None
            and recommended_action != executed_action
        ):
            parts.append(
                "The executed action differs from the policy recommendation."
            )

        if q_head_explanation:
            contributions = q_head_explanation.get("head_contributions", {})
            if contributions:
                descriptions = []
                for name, item in contributions.items():
                    value = float(item["q_value"])
                    impact = item.get("impact", "unknown")
                    descriptions.append(
                        f"{name.replace('_', ' ')} contributed "
                        f"{value:+.3f} ({impact})"
                    )
                parts.append(
                    "The DQN value decomposition for the executed action is: "
                    + "; ".join(descriptions)
                    + "."
                )
        else:
            parts.append(
                "A Q-head decomposition was not available for this policy decision."
            )

        if shap_explanation:
            top_features = shap_explanation.get("top_features", [])
            if top_features:
                descriptions = [
                    f"{item['feature']} ({float(item['shap_value']):+.3f})"
                    for item in top_features[:5]
                ]
                parts.append(
                    "The strongest SHAP factors influencing this action value were: "
                    + ", ".join(descriptions)
                    + "."
                )

        if counterfactual_explanation:
            if counterfactual_explanation.get("found"):
                parts.append(
                    "Counterfactual analysis: "
                    + str(counterfactual_explanation.get("message", ""))
                )
            else:
                parts.append(
                    "Counterfactual analysis did not find a single-feature "
                    "change among the tested values that changed the selected action."
                )

        if deletion_test:
            changed = bool(deletion_test.get("action_changed", False))
            removed = int(deletion_test.get("features_ablated", 0))
            original = deletion_test.get("original_action")
            ablated = deletion_test.get("ablated_action")

            if changed:
                parts.append(
                    f"Deletion test: replacing {removed} top SHAP feature(s) "
                    f"with their background means changed the selected action "
                    f"from {original} to {ablated}."
                )
            else:
                parts.append(
                    f"Deletion test: replacing {removed} top SHAP feature(s) "
                    "with their background means did not change the selected action."
                )

        if alerts:
            parts.append(
                "Progress monitor alerts: " + "; ".join(map(str, alerts)) + "."
            )

        parts.append(
            "Counterfactual and deletion results describe model behavior under "
            "feature perturbations; they do not establish causal effects."
        )

        return " ".join(parts)
