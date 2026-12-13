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
from policy import PPOPolicy
from src.environment import MainLearningEnv, MAIN_PROFILE_SPECS
from src.multiagent.pipeline import run_episode
from src.xai.shap_explainer import ShapActionExplainer
from src.xai.counterfactual_explainer import CounterfactualExplainer


CHECKPOINT_DIR = ROOT / "results" / "m3" / "checkpoints"
PPO_CHECKPOINT_DIR = ROOT
QLOG_DIR = ROOT / "results" / "m3" / "q_logs"


st.set_page_config(
    page_title="Adaptive Learning XAI Dashboard",
    page_icon="??",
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
        width='stretch',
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
            width='stretch',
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
                width='stretch',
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


def main():
    st.title("Adaptive Learning - XAI Dashboard")
    st.write(
        "Run a simulated student episode, inspect the Multi-Agent decisions, "
        "and understand the selected agent's recommendations."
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
        width="stretch",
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

    result = st.session_state.get("episode_result")

    if result is None:
        st.info(
            "Choose an agent, checkpoint, and student profile, then click "
            "'Run Learning Episode'."
        )
        return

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


if __name__ == "__main__":
    main()
