from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Make the repository root importable when Streamlit runs this file.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.agents.ppo.policy import PPOPolicy
from src.algorithms.dynamic_programming import value_iteration
from src.algorithms.tabular_q_learning import evaluate_tabular_policy, train_q_learning
from src.environment import MainLearningEnv, MAIN_PROFILE_SPECS, StudentEnv, TABULAR_PROFILES
from src.evaluation import (
    FixedPathPolicy,
    GreedyWeakestPolicy,
    RandomValidPolicy,
    RuleBasedPolicy,
    evaluate_policy,
)
from src.idea19 import (
    PROFILES as IDEA19_PROFILES,
    TOPICS as IDEA19_TOPICS,
    FixedCurriculumPolicy as Idea19FixedPolicy,
    GreedyRulePolicy as Idea19GreedyPolicy,
    Idea19StudentEnv,
    OffPolicyMCAgent,
    OnPolicyMCAgent,
    RandomPolicy as Idea19RandomPolicy,
    TwoAgentMCTutor,
    action_label as idea19_action_label,
    decode_state as idea19_decode_state,
    evaluate_tabular_agent as idea19_evaluate,
    explain_tabular_decision,
    policy_heatmap_rows,
    policy_iteration as idea19_policy_iteration,
    value_iteration as idea19_value_iteration,
)
from src.multiagent.pipeline import run_episode
from src.xai.shap_explainer import ShapActionExplainer
from src.xai.counterfactual_explainer import CounterfactualExplainer


CHECKPOINT_DIR = ROOT / "results" / "m3" / "checkpoints"
PPO_CHECKPOINT_DIR = ROOT / "results" / "m4" / "checkpoints"
QLOG_DIR = ROOT / "results" / "m3" / "q_logs"


st.set_page_config(
    page_title="Adaptive Learning XAI Dashboard",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_agent(checkpoint_path: str):
    """Load and cache a trained DQN checkpoint."""
    return DoubleDQNAgent.load(checkpoint_path, device="cpu")


@st.cache_resource
def load_ppo_model(checkpoint_path: str):
    """Load and cache a trained MaskablePPO checkpoint."""
    from sb3_contrib import MaskablePPO
    return MaskablePPO.load(checkpoint_path, device="cpu")


@st.cache_data
def load_background(npz_path: str):
    """Load background observations for on-demand SHAP."""
    with np.load(npz_path) as data:
        if "obs" not in data.files:
            raise ValueError("The selected Q-log does not contain 'obs'.")
        return data["obs"][:32].astype(np.float32).copy()


def get_checkpoints():
    """Return available checkpoint filenames."""
    if not CHECKPOINT_DIR.exists():
        return []
    return sorted(path.name for path in CHECKPOINT_DIR.glob("*.pt"))


def get_ppo_checkpoints():
    """Return trained PPO final checkpoints stored in the repository root."""
    if not PPO_CHECKPOINT_DIR.exists():
        return []

    return sorted(
        path.name
        for path in PPO_CHECKPOINT_DIR.glob("ppo_*_final.zip")
        if path.is_file()
    )


def get_topic_names(env):
    """Extract topic names from the environment feature names."""
    names = []
    for feature in env.feature_names[:20]:
        if feature.startswith("mastery_est[") and feature.endswith("]"):
            names.append(feature[len("mastery_est["):-1])
    return names


def get_explanation_messages(result):
    """Extract explanation messages from the Blackboard trace."""
    return [
        message["payload"]
        for message in result["blackboard_trace"]
        if message.get("kind") == "explanation"
    ]


def show_metrics(result):
    """Display episode-level performance metrics."""
    st.subheader("Episode Performance")

    columns = st.columns(4)
    columns[0].metric(
        "Final Simulated Mastery",
        f'{result["final_mastery_mean"]:.1%}',
    )
    columns[1].metric(
        "Learning Gain",
        f'{result["learning_gain"]:.1%}',
    )
    columns[2].metric(
        "Cumulative Reward",
        f'{result["cumulative_reward"]:.2f}',
    )
    columns[3].metric(
        "Steps to 80% Mastery",
        str(result["steps_to_80_mastery"]),
    )

    columns = st.columns(3)
    columns[0].metric(
        "Prerequisite Violation Rate",
        f'{result["prereq_violation_rate"]:.1%}',
    )
    columns[1].metric(
        "Frustration Rate",
        f'{result["frustration_rate"]:.1%}',
    )
    columns[2].metric(
        "Forced Revisions",
        str(result["forced_revisions"]),
    )

    st.caption(
        "Final simulated mastery is an evaluation metric from the environment. "
        "It is not used as an input to the XAI explanations."
    )


def show_mastery_chart(result, env):
    """Plot final simulated mastery by topic."""
    st.subheader("Final Mastery by Topic")

    topic_names = get_topic_names(env)
    mastery = result["final_mastery"]

    if len(topic_names) != len(mastery):
        st.warning("Could not match all mastery values to topic names.")
        return

    frame = pd.DataFrame({
        "Topic": topic_names,
        "Final Mastery": mastery,
    }).set_index("Topic")

    st.bar_chart(frame)


def show_mastery_over_time(result):
    """Plot average estimated mastery across episode steps."""
    st.subheader("Estimated Mastery Over Time")

    history = result.get("mastery_history", [])

    if not history:
        st.info("Mastery history is not available for this episode.")
        return

    steps = []
    for values in history:
        if not values:
            continue
        steps.append(sum(values) / len(values))

    if not steps:
        st.warning("Could not calculate the mastery trajectory.")
        return

    frame = pd.DataFrame({
        "Estimated Mastery": steps,
    }, index=range(len(steps)))

    frame.index.name = "Step"
    st.line_chart(frame, y="Estimated Mastery")

    st.caption(
        "Shows average estimated mastery across topics at each step. "
        "These are observable estimates, not hidden true mastery values."
    )


def show_episode_decisions(messages):
    """Display the executed actions and their explanations."""
    st.subheader("Multi-Agent Decisions")

    rows = []
    for item in messages:
        rows.append({
            "Step": item["step"],
            "Activity": item["action_description"],
            "Recommended Action ID": item["recommended_action"],
            "Executed Action ID": item["executed_action"],
            "Monitor Override": item["forced_revision"],
            "Explanation": item["text"],
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )

    forced = [item for item in messages if item["forced_revision"]]
    if forced:
        st.info(
            f"The Progress Monitor forced revision in {len(forced)} step(s)."
        )
    else:
        st.success("No forced revision was needed in this episode.")


def show_step_explanation(messages, checkpoint_path, agent, env):
    """Inspect Q-head contributions and generate SHAP on demand."""
    st.subheader("Explain an Individual Decision")

    if not messages:
        st.warning("No explanation messages are available.")
        return

    step_options = {
        f'Step {item["step"]}: {item["action_description"]}': index
        for index, item in enumerate(messages)
    }

    selected_label = st.selectbox(
        "Select a decision",
        list(step_options.keys()),
    )
    selected_index = step_options[selected_label]
    selected = messages[selected_index]

    st.markdown(f'**Executed activity:** {selected["action_description"]}')
    st.markdown(f'**Recommended action ID:** {selected["recommended_action"]}')
    st.markdown(f'**Executed action ID:** {selected["executed_action"]}')

    if selected["forced_revision"]:
        st.warning("The Progress Monitor overrode the policy recommendation.")

    st.markdown("**Explanation Agent**")
    st.write(selected["text"])

    q_explanation = selected.get("q_head_explanation")
    if q_explanation:
        st.markdown("**DQN Q-Head Contributions**")

        head_rows = []
        for name, contribution in q_explanation["head_contributions"].items():
            head_rows.append({
                "Reward Head": name,
                "Q Contribution": contribution["q_value"],
                "Reward Units": contribution["reward_units"],
                "Impact": contribution["impact"],
            })

        st.dataframe(
            pd.DataFrame(head_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.metric("Total Q-Value", f'{q_explanation["total_q"]:.5f}')
    else:
        st.info("Q-head decomposition is not available for this policy.")

    st.divider()
    st.markdown("**SHAP Feature Explanation**")
    st.caption(
        "SHAP is calculated only when requested. It explains the selected "
        "executed action using the observation from before that action."
    )

    qlog_path = QLOG_DIR / f"{Path(checkpoint_path).stem}.npz"

    if not qlog_path.exists():
        st.warning(
            "No matching Q-log was found for this checkpoint. "
            "SHAP background observations are unavailable."
        )
        return

    if st.button("Generate SHAP Explanation", type="primary"):
        try:
            background = load_background(str(qlog_path))
            observation = np.asarray(
                selected["decision_observation"],
                dtype=np.float32,
            )

            explainer = ShapActionExplainer(
                agent=agent,
                feature_names=env.feature_names,
                background_observations=background,
            )

            try:
                with st.spinner("Calculating SHAP values..."):
                    shap_result = explainer.explain(
                        observation,
                        int(selected["executed_action"]),
                        top_k=10,
                    )
            finally:
                explainer.close()

            st.session_state["shap_result"] = shap_result
            st.session_state["shap_context"] = (
                str(checkpoint_path),
                selected_index,
            )

        except Exception as exc:
            st.error(f"SHAP calculation failed: {exc}")

    shap_context = st.session_state.get("shap_context")
    current_context = (str(checkpoint_path), selected_index)

    if (
        st.session_state.get("shap_result") is not None
        and shap_context == current_context
    ):
        shap_result = st.session_state["shap_result"]

        st.success("SHAP explanation generated.")

        columns = st.columns(2)
        columns[0].metric("Action Q-Value", f'{shap_result["q_value"]:.5f}')
        columns[1].metric("SHAP Base Value", f'{shap_result["base_value"]:.5f}')

        features = shap_result["top_features"]

        if features:
            feature_frame = pd.DataFrame([
                {
                    "Feature": item["feature"],
                    "SHAP Value": item["shap_value"],
                    "Observation Value": item["observation_value"],
                    "Impact": item["impact"],
                }
                for item in features
            ])

            st.markdown("**Top Features Influencing the Action Value**")
            st.dataframe(
                feature_frame,
                use_container_width=True,
                hide_index=True,
            )

            chart_frame = feature_frame[
                ["Feature", "SHAP Value"]
            ].set_index("Feature")

            st.bar_chart(chart_frame)

        st.caption(
            f'Method: {shap_result["method"]} | '
            f'Features analyzed: {shap_result["feature_count"]}'
        )


        st.divider()
        st.markdown("**Counterfactual and Deletion Analysis**")
        st.caption(
            "These tests perturb input features to inspect model behavior. "
            "They do not establish causal relationships."
        )

        action_mask_values = selected.get("action_mask")
        observation_values = selected.get("decision_observation")

        if action_mask_values is None or observation_values is None:
            st.warning(
                "This episode does not contain the saved observation/action mask. "
                "Run a new episode after updating the pipeline."
            )
        elif not features:
            st.info("No SHAP features are available for further analysis.")
        else:
            analysis_context = (str(checkpoint_path), selected_index)
            counterfactual_context = st.session_state.get("counterfactual_context")
            deletion_context = st.session_state.get("deletion_context")

            cf_col, deletion_col = st.columns(2)

            with cf_col:
                if st.button("Find Counterfactual", key="run_counterfactual"):
                    try:
                        background = load_background(str(qlog_path))
                        observation = np.asarray(observation_values, dtype=np.float32)
                        action_mask = np.asarray(action_mask_values, dtype=bool)

                        explainer = CounterfactualExplainer(
                            agent=agent,
                            feature_names=env.feature_names,
                            background_observations=background,
                        )
                        with st.spinner("Searching for an action-changing scenario..."):
                            result = explainer.explain(
                                observation,
                                action_mask,
                                features,
                            )

                        st.session_state["counterfactual_result"] = result
                        st.session_state["counterfactual_context"] = analysis_context
                    except Exception as exc:
                        st.error(f"Counterfactual analysis failed: {exc}")

            with deletion_col:
                if st.button("Run Deletion Test", key="run_deletion_test"):
                    try:
                        background = load_background(str(qlog_path))
                        observation = np.asarray(observation_values, dtype=np.float32)
                        action_mask = np.asarray(action_mask_values, dtype=bool)

                        explainer = CounterfactualExplainer(
                            agent=agent,
                            feature_names=env.feature_names,
                            background_observations=background,
                        )
                        with st.spinner("Testing the effect of removing top features..."):
                            result = explainer.deletion_test(
                                observation,
                                action_mask,
                                features,
                                top_k=5,
                            )

                        st.session_state["deletion_result"] = result
                        st.session_state["deletion_context"] = analysis_context
                    except Exception as exc:
                        st.error(f"Deletion test failed: {exc}")

            if (
                st.session_state.get("counterfactual_result") is not None
                and counterfactual_context == analysis_context
            ):
                cf_result = st.session_state["counterfactual_result"]
                st.markdown("**Counterfactual Result**")
                if cf_result.get("found"):
                    change = cf_result["feature_change"]
                    st.success(cf_result["message"])
                    st.write(
                        f'Feature: **{change["feature"]}** | '
                        f'Original value: **{change["original_value"]:.4f}** | '
                        f'Counterfactual value: **{change["counterfactual_value"]:.4f}**'
                    )
                    st.write(
                        f'Action changed from **{cf_result["original_action"]}** '
                        f'to **{cf_result["counterfactual_action"]}**.'
                    )
                else:
                    st.info(cf_result.get("message", "No action-changing counterfactual found."))
                st.caption(
                    f'Candidate scenarios tested: {cf_result.get("candidates_tested", 0)}'
                )

            if (
                st.session_state.get("deletion_result") is not None
                and deletion_context == analysis_context
            ):
                deletion_result = st.session_state["deletion_result"]
                st.markdown("**Deletion Test Result**")
                st.write(
                    f'Original action: **{deletion_result["original_action"]}** | '
                    f'Ablated action: **{deletion_result["ablated_action"]}**'
                )
                if deletion_result["action_changed"]:
                    st.success("The selected action changed after feature ablation.")
                else:
                    st.info("The selected action did not change after feature ablation.")
                st.write(
                    f'Features ablated: {deletion_result["features_ablated"]}'
                )
                st.write(
                    f'Method: {deletion_result["method"]}'
                )



def show_ppo_decision_explanation(messages):
    """Show policy decisions and available explanations for PPO."""
    st.subheader("Explain an Individual PPO Decision")

    if not messages:
        st.warning("No explanation messages were found in the Blackboard trace.")
        return

    step_options = {
        f'Step {item["step"]}: {item["action_description"]}': index
        for index, item in enumerate(messages)
    }

    selected_label = st.selectbox(
        "Select a PPO decision",
        list(step_options.keys()),
        key="ppo_decision_select",
    )
    selected = messages[step_options[selected_label]]

    st.markdown(f'**Activity:** {selected["action_description"]}')
    st.markdown(f'**Recommended action ID:** {selected["recommended_action"]}')
    st.markdown(f'**Executed action ID:** {selected["executed_action"]}')

    if selected["forced_revision"]:
        st.warning("The Progress Monitor overrode the PPO recommendation.")

    st.markdown("**Explanation Agent**")
    st.write(selected.get("text", "No explanation text was recorded."))

    st.info(
        "This PPO policy does not expose the DQN Q-head values used by the "
        "current SHAP, Counterfactual, and Deletion explainers. Those analyses "
        "are therefore not displayed for PPO."
    )


def show_idea19_tab():
    """Run the Idea 19 81-state MDP: DP, On/Off-Policy MC, Two-Agent MC Tutor, and Q-table XAI."""
    st.subheader("Idea 19: 81-State Personalized Learning Path (DP, MC, Two-Agent, XAI)")
    st.caption(
        "4 topics (Variables, Loops, Functions, Recursion) x 3 mastery levels = 81 states, "
        "12 actions (topic x difficulty). Compares DP Gold Standard, On-Policy MC, "
        "Off-Policy MC (Weighted/Ordinary IS), and Cooperative Two-Agent MC Tutor."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        profile = st.selectbox("Student Profile", list(IDEA19_PROFILES.keys()), index=1, key="i19_prof")
    with c2:
        n_train = st.slider("MC Training Episodes", 500, 4000, 1500, 500, key="i19_eps")
    with c3:
        off_variant = st.selectbox("Off-Policy IS Variant", ["weighted_is", "ordinary_is", "naive"], key="i19_var")

    if st.button("Train & Compare All Idea 19 Agents", type="primary", key="i19_run"):
        with st.spinner("Computing DP optimal policy and training MC & Two-Agent tutors..."):
            env = Idea19StudentEnv(profile=profile, seed=0)
            P, R = env.get_model()
            V_vi, Q_vi, pi_vi = idea19_value_iteration(P, R, gamma=0.95)
            V_pi, _, pi_pi = idea19_policy_iteration(P, R, gamma=0.95)

            on_mc = OnPolicyMCAgent(epsilon=0.3, epsilon_end=0.05, seed=1)
            on_mc.train(env, n_episodes=n_train)

            off_mc = OffPolicyMCAgent(variant=off_variant, epsilon=0.25, seed=2)
            off_mc.train(env, n_episodes=n_train)

            two_agent = TwoAgentMCTutor(epsilon=0.25, epsilon_end=0.05, seed=3)
            two_agent.train(env, n_episodes=n_train)

            policies = {
                "DP Optimal (VI/PI)": lambda s: int(pi_vi[s]),
                "On-Policy MC (RL #1)": lambda s: on_mc.select_action(s, greedy=True),
                f"Off-Policy MC ({off_variant}) (RL #2)": lambda s: off_mc.select_action(s, greedy=True),
                "Two-Agent MC Tutor (MAS)": lambda s: two_agent.select_action(s, greedy=True),
                "Greedy Rule Baseline": lambda s: Idea19GreedyPolicy().select_action(s),
                "Fixed Curriculum Baseline": lambda s: Idea19FixedPolicy().select_action(s),
                "Random Baseline": lambda s: Idea19RandomPolicy(seed=0).select_action(s),
            }

            rows = []
            for name, fn in policies.items():
                m = idea19_evaluate(env, fn, n_episodes=100, seed=42)
                rows.append({
                    "Agent": name,
                    "Mean Return": round(m["mean_return"], 2),
                    "95% CI": round(m["ci95_return"], 2),
                    "Mean Steps": round(m["mean_steps"], 2),
                    "Success Rate": f'{m["success_rate"]:.1%}',
                    "Final Mastery": f'{m["final_mastery"]:.1%}',
                })

            st.session_state["i19_state"] = {
                "profile": profile,
                "vi_pi_agree": bool(np.array_equal(pi_vi, pi_pi)),
                "table": rows,
                "Q_vi": Q_vi,
                "pi_vi": pi_vi,
                "on_mc_Q": on_mc.Q,
                "on_mc_N": on_mc.N,
                "off_mc_Q": off_mc.Q,
                "off_mc_N": off_mc.N,
                "two_agent": two_agent,
            }

    state = st.session_state.get("i19_state")
    if state is None:
        st.info("Click **Train & Compare All Idea 19 Agents** to run DP, On-Policy MC, Off-Policy MC, and Two-Agent MC.")
        return

    st.success(
        f'Profile `{state["profile"]}` ready | DP Value Iteration & Policy Iteration agree: **{state["vi_pi_agree"]}**'
    )
    df_i19 = pd.DataFrame(state["table"])
    st.dataframe(df_i19, use_container_width=True, hide_index=True)
    st.bar_chart(df_i19.set_index("Agent")[["Mean Return"]])

    st.divider()
    st.markdown("**Run Explained Episode (Counterfactual + Rule-Based + Q-Margin + Visit Count N(s,a))**")
    agent_choice = st.selectbox(
        "Select agent to explain",
        ["On-Policy MC", "Off-Policy MC", "DP Optimal", "Two-Agent MC Tutor"],
        key="i19_exp_agent",
    )
    ep_seed = st.number_input("Episode Seed", min_value=0, max_value=9999, value=7, key="i19_seed")

    if st.button("Simulate Explained Episode", key="i19_sim_ep"):
        env = Idea19StudentEnv(profile=state["profile"], seed=int(ep_seed))
        s = env.reset(seed=int(ep_seed))
        done = False
        trace = []
        step_num = 1
        while not done:
            if agent_choice == "On-Policy MC":
                Q_use, N_use = state["on_mc_Q"], state["on_mc_N"]
                a = int(np.argmax(Q_use[s]))
                exp = explain_tabular_decision(s, Q_use, N_use, pi_star=state["pi_vi"], action_id=a)
            elif agent_choice == "Off-Policy MC":
                Q_use, N_use = state["off_mc_Q"], state["off_mc_N"]
                a = int(np.argmax(Q_use[s]))
                exp = explain_tabular_decision(s, Q_use, N_use, pi_star=state["pi_vi"], action_id=a)
            elif agent_choice == "DP Optimal":
                Q_use = state["Q_vi"]
                a = int(state["pi_vi"][s])
                exp = explain_tabular_decision(s, Q_use, None, pi_star=state["pi_vi"], action_id=a)
            else:
                team = state["two_agent"]
                a, t, d = team.select_action_parts(s, greedy=True)
                exp = explain_tabular_decision(s, state["on_mc_Q"], None, pi_star=state["pi_vi"], action_id=a)
                exp["rule_based_explanation"] = (
                    f"[Topic Agent -> {IDEA19_TOPICS[t]}, Difficulty Agent -> {['Easy','Medium','Hard'][d]}] "
                    + exp["rule_based_explanation"]
                )

            ns, r, done, _ = env.step(a)
            trace.append({
                "Step": step_num,
                "State": str(idea19_decode_state(s)),
                "Recommended": idea19_action_label(a),
                "Reward": round(r, 2),
                "Q-Margin": round(exp["q_margin"], 3),
                "Confidence": exp["confidence"],
                "Matches DP*": exp["faithful_to_dp"],
                "Rule-Based Reason": exp["rule_based_explanation"],
                "Counterfactual": exp["counterfactual_explanation"],
            })
            s = ns
            step_num += 1
        st.session_state["i19_ep_trace"] = trace

    if "i19_ep_trace" in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state["i19_ep_trace"]), use_container_width=True, hide_index=True)

    with st.expander("Global Policy Heatmap (On-Policy MC across all 80 non-terminal states)"):
        st.dataframe(pd.DataFrame(policy_heatmap_rows(state["on_mc_Q"])), use_container_width=True, hide_index=True)


def show_comparison_tab(selected_profile: str):
    """Compare Double DQN, MaskablePPO, and baseline policies."""
    st.subheader("RL Algorithms & Baselines Comparison")
    st.caption(
        "Compares the two deep RL algorithms (Masked Double DQN and MaskablePPO) "
        "against heuristic and naive baselines on the 20-topic BKT/IRT environment."
    )

    benchmark_rows = [
        {"Policy": "Rule-Based Heuristic", "Type": "Baseline", "Cumulative Reward": "26.65", "Learning Gain": "0.182", "Prereq Violations": "0.000"},
        {"Policy": "Double DQN (5 seeds, greedy)", "Type": "RL #1", "Cumulative Reward": "24.20 ± 2.65", "Learning Gain": "0.155 ± 0.011", "Prereq Violations": "0.000"},
        {"Policy": "MaskablePPO (5 seeds, stochastic)", "Type": "RL #2", "Cumulative Reward": "27.53 ± 2.87", "Learning Gain": "0.171 ± 0.015", "Prereq Violations": "0.000"},
        {"Policy": "MaskablePPO (5 seeds, deterministic)", "Type": "RL #2", "Cumulative Reward": "21.23 ± 4.38", "Learning Gain": "0.140 ± 0.017", "Prereq Violations": "0.000"},
        {"Policy": "Random Valid", "Type": "Baseline", "Cumulative Reward": "21.32", "Learning Gain": "0.142", "Prereq Violations": "0.000"},
        {"Policy": "Greedy Weakest", "Type": "Baseline", "Cumulative Reward": "13.67", "Learning Gain": "0.100", "Prereq Violations": "0.000"},
        {"Policy": "Fixed Curriculum Path", "Type": "Baseline", "Cumulative Reward": "3.39", "Learning Gain": "0.048", "Prereq Violations": "0.000"},
    ]
    st.markdown("**Recorded 200-Student Test Benchmark (from `comparison_report.md`)**")
    st.dataframe(pd.DataFrame(benchmark_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown(f"**Run Live Comparison on Profile: `{selected_profile}`**")

    dqn_ckpts = get_checkpoints()
    ppo_ckpts = get_ppo_checkpoints()
    col1, col2, col3 = st.columns(3)
    with col1:
        n_eval = st.slider("Test episodes per policy", min_value=5, max_value=30, value=10, step=5)
    with col2:
        dqn_choice = st.selectbox("DQN checkpoint", dqn_ckpts, key="cmp_dqn") if dqn_ckpts else None
    with col3:
        ppo_choice = st.selectbox("PPO checkpoint", ppo_ckpts, key="cmp_ppo") if ppo_ckpts else None

    if st.button("Run Live Comparison", type="primary", key="run_live_cmp"):
        env_kwargs = {"profile": selected_profile}
        policies = {
            "Rule-Based": lambda: RuleBasedPolicy(),
            "Greedy Weakest": lambda: GreedyWeakestPolicy(),
            "Random Valid": lambda: RandomValidPolicy(seed=0),
            "Fixed Path": lambda: FixedPathPolicy(),
        }
        if dqn_choice:
            dqn_agent = load_agent(str(CHECKPOINT_DIR / dqn_choice))
            policies["Double DQN"] = lambda a=dqn_agent: DQNPolicy(a)
        if ppo_choice:
            ppo_model = load_ppo_model(str(PPO_CHECKPOINT_DIR / ppo_choice))
            policies["MaskablePPO"] = lambda m=ppo_model: PPOPolicy(m, deterministic=True, use_mask=True)

        rows = []
        progress = st.progress(0.0)
        total = len(policies)
        for idx, (name, factory) in enumerate(policies.items(), start=1):
            summary = evaluate_policy(factory, n_episodes=n_eval, base_seed=30000, env_kwargs=env_kwargs)
            rows.append({
                "Policy": name,
                "Reward (mean)": round(summary["cumulative_reward"][0], 3),
                "Reward (95% CI)": round(summary["cumulative_reward"][1], 3),
                "Learning Gain": round(summary["learning_gain"][0], 4),
                "Frustration Rate": round(summary["frustration_rate"][0], 4),
                "Prereq Violations": round(summary["prereq_violation_rate"][0], 4),
            })
            progress.progress(idx / total)

        st.session_state["live_cmp_df"] = pd.DataFrame(rows)

    if "live_cmp_df" in st.session_state:
        df_cmp = st.session_state["live_cmp_df"]
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)
        st.bar_chart(df_cmp.set_index("Policy")[["Reward (mean)"]])


def show_multiagent_tab(result):
    """Display the 5-agent architecture and inspect the Blackboard trace."""
    st.subheader("Multi-Agent System Architecture & Blackboard Trace")
    agents_info = [
        {"Agent": "1. Student Simulator", "Role": "BKT / IRT stochastic student model with forgetting, slip, guess, and profile traits."},
        {"Agent": "2. Assessment Agent", "Role": "Estimates per-topic mastery from observed student responses and response times."},
        {"Agent": "3. Curriculum Agent", "Role": "Enforces prerequisite DAG constraints and computes the valid action mask."},
        {"Agent": "4. Recommendation Agent", "Role": "Masked Double DQN or MaskablePPO policy selecting the next (topic, activity)."},
        {"Agent": "5. Progress Monitor Agent", "Role": "Detects stalling/frustration/forgetting and overrides with a revision action when needed."},
        {"Agent": "6. Explanation Agent (XAI)", "Role": "Generates human-readable reasons, Q-head decomposition, SHAP, and counterfactuals."},
    ]
    st.dataframe(pd.DataFrame(agents_info), use_container_width=True, hide_index=True)

    st.divider()
    if result is None:
        st.info("Run an episode in the 'Interactive Tutor & XAI' tab to inspect the live Blackboard trace.")
        return

    trace = result.get("blackboard_trace", [])
    if not trace:
        st.warning("No Blackboard messages were recorded for this episode.")
        return

    kinds = sorted({msg.get("kind", "unknown") for msg in trace})
    selected_kinds = st.multiselect("Filter Blackboard message kinds", kinds, default=kinds)
    filtered = [msg for msg in trace if msg.get("kind") in selected_kinds]
    st.caption(f"Showing {len(filtered)} of {len(trace)} Blackboard messages.")

    for msg in filtered[:100]:
        step = msg.get("step", "-")
        kind = msg.get("kind", "unknown")
        sender = msg.get("sender", "system")
        with st.expander(f"Step {step} | [{kind}] from `{sender}`"):
            st.json(msg.get("payload", msg))


def show_tabular_tab():
    """Run the 243-state tabular StudentEnv: DP Value Iteration vs Tabular Q-Learning."""
    st.subheader("Tabular Sanity Check: Dynamic Programming vs Tabular Q-Learning")
    st.caption(
        "Uses the 5-topic, 243-state, 15-action tabular StudentEnv with exact (P, R) model export "
        "to compare exact Dynamic Programming (Value Iteration) against model-free Tabular Q-Learning."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        tab_profile = st.selectbox("Tabular Student Profile", sorted(TABULAR_PROFILES.keys()), index=0)
    with col2:
        episodes = st.slider("Q-Learning training episodes", min_value=500, max_value=5000, value=1500, step=500)
    with col3:
        eval_eps = st.slider("Evaluation episodes", min_value=50, max_value=300, value=100, step=50)

    if st.button("Run DP vs Q-Learning", type="primary", key="run_tabular_btn"):
        with st.spinner("Exporting exact (P, R) model, running Value Iteration, and training Q-Learning..."):
            env = StudentEnv(profile=tab_profile, seed=0)
            P, R = env.get_model()
            V_star, dp_policy = value_iteration(P, R, gamma=0.95)
            Q_tab, q_policy = train_q_learning(env, episodes=episodes, gamma=0.95, seed=0)

            dp_return = evaluate_tabular_policy(env, dp_policy, n_episodes=eval_eps, seed=100)
            q_return = evaluate_tabular_policy(env, q_policy, n_episodes=eval_eps, seed=100)
            agreement = float(np.mean(dp_policy == q_policy))

            st.session_state["tabular_results"] = {
                "profile": tab_profile,
                "n_states": env.n_states,
                "n_actions": env.n_actions,
                "v0": float(V_star[0]),
                "dp_return": dp_return,
                "q_return": q_return,
                "agreement": agreement,
            }

    if "tabular_results" in st.session_state:
        res = st.session_state["tabular_results"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("State / Action Space", f'{res["n_states"]} / {res["n_actions"]}')
        c2.metric("DP Optimal Return", f'{res["dp_return"]:.2f}')
        c3.metric("Q-Learning Return", f'{res["q_return"]:.2f}')
        c4.metric("Policy Agreement", f'{res["agreement"]:.1%}')
        st.caption(f'Profile: `{res["profile"]}` | Optimal start state value V*(0) = {res["v0"]:.3f}')


def main():
    st.title("Adaptive Learning - XAI Dashboard")
    st.write(
        "Run a simulated student episode, inspect the Multi-Agent decisions, "
        "compare RL algorithms, and explore XAI explanations."
    )

    st.sidebar.header("Episode Configuration")

    agent_type = st.sidebar.selectbox(
        "Agent",
        ["DQN", "PPO"],
        key="agent_type_select",
    )

    if agent_type == "DQN":
        checkpoints = get_checkpoints()
        if not checkpoints:
            st.error(f"No DQN checkpoints found in: {CHECKPOINT_DIR}")
            return

        default_checkpoint = (
            "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
        )
        default_index = (
            checkpoints.index(default_checkpoint)
            if default_checkpoint in checkpoints else 0
        )

        selected_checkpoint = st.sidebar.selectbox(
            "DQN Checkpoint",
            checkpoints,
            index=default_index,
        )
        checkpoint_path = CHECKPOINT_DIR / selected_checkpoint

    else:
        checkpoints = get_ppo_checkpoints()
        if not checkpoints:
            st.error(
                "No PPO final checkpoints found in the repository root. "
                "Expected files matching ppo_*_final.zip."
            )
            return

        default_checkpoint = (
            "ppo_mixed_seed0_lr0.0003_n1024_b128_ep10_g0.95_l0.95_c0.2_e0.01_h128x128_final.zip"
        )
        default_index = (
            checkpoints.index(default_checkpoint)
            if default_checkpoint in checkpoints else 0
        )

        selected_checkpoint = st.sidebar.selectbox(
            "PPO Checkpoint",
            checkpoints,
            index=default_index,
        )
        checkpoint_path = PPO_CHECKPOINT_DIR / selected_checkpoint

    profile_names = list(MAIN_PROFILE_SPECS.keys())
    selected_profile = st.sidebar.selectbox(
        "Student Profile",
        profile_names,
        index=profile_names.index("average") if "average" in profile_names else 0,
    )

    seed = st.sidebar.number_input(
        "Random Seed",
        min_value=0,
        max_value=999999,
        value=11,
        step=1,
    )

    use_monitor = st.sidebar.checkbox(
        "Enable Progress Monitor",
        value=True,
    )

    st.sidebar.caption(
        "The checkpoint controls the trained policy. "
        "The profile controls the simulated student's behavior."
    )

    run_clicked = st.sidebar.button(
        "Run Learning Episode",
        type="primary",
        use_container_width=True,
    )

    if run_clicked:
        try:
            with st.spinner(f"Loading {agent_type} and running the episode..."):
                if agent_type == "DQN":
                    agent = load_agent(str(checkpoint_path))
                    policy = DQNPolicy(agent)
                else:
                    model = load_ppo_model(str(checkpoint_path))
                    policy = PPOPolicy(
                        model,
                        deterministic=True,
                        use_mask=True,
                    )

                env = MainLearningEnv()
                result = run_episode(
                    env=env,
                    policy=policy,
                    profile=selected_profile,
                    seed=int(seed),
                    use_monitor=use_monitor,
                )

                st.session_state["episode_result"] = result
                st.session_state["episode_agent_type"] = agent_type
                st.session_state["episode_checkpoint"] = str(checkpoint_path)
                st.session_state["episode_profile"] = selected_profile
                st.session_state["episode_seed"] = int(seed)
                st.session_state["episode_monitor"] = use_monitor

                # Clear explanations from any previous run.
                for key in (
                    "shap_result",
                    "shap_context",
                    "counterfactual_result",
                    "counterfactual_context",
                    "deletion_result",
                    "deletion_context",
                ):
                    st.session_state.pop(key, None)

                st.success(f"{agent_type} episode completed successfully.")

        except Exception as exc:
            st.exception(exc)
            return

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Idea 19: 81-State MC & Two-Agent",
        "Interactive Tutor & XAI (DQN/PPO)",
        "RL Comparison & Baselines",
        "Multi-Agent & Blackboard",
        "Tabular DP vs Q-Learning",
    ])

    result = st.session_state.get("episode_result")

    with tab1:
        show_idea19_tab()

    with tab2:
        if result is None:
            st.info(
                "Choose an agent, checkpoint, and student profile in the sidebar, then click "
                "'Run Learning Episode'."
            )
        else:
            previous_agent_type = st.session_state["episode_agent_type"]
            previous_checkpoint = st.session_state["episode_checkpoint"]
            previous_profile = st.session_state["episode_profile"]
            previous_seed = st.session_state["episode_seed"]

            st.caption(
                f'Last run: {previous_agent_type} | '
                f'{Path(previous_checkpoint).name} | '
                f'Profile: {previous_profile} | Seed: {previous_seed}'
            )

            show_metrics(result)

            env = MainLearningEnv()
            show_mastery_chart(result, env)
            show_mastery_over_time(result)

            messages = get_explanation_messages(result)
            show_episode_decisions(messages)

            if previous_agent_type == "DQN":
                try:
                    agent = load_agent(previous_checkpoint)
                    show_step_explanation(
                        messages,
                        previous_checkpoint,
                        agent,
                        env,
                    )
                except Exception as exc:
                    st.error(f"Could not load the DQN XAI components: {exc}")
            else:
                show_ppo_decision_explanation(messages)

    with tab3:
        show_comparison_tab(selected_profile)

    with tab4:
        show_multiagent_tab(result)

    with tab5:
        show_tabular_tab()


if __name__ == "__main__":
    main()
