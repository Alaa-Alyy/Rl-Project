"""FastAPI application serving the Adaptive Learning XAI API and offline SPA."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np

from src.environment import MAIN_CURRICULUM, MainLearningEnv
from src.environment.encoding import ACTIVITIES, decode_action
from src.multiagent.pipeline import run_episode
from src.xai.counterfactual_explainer import CounterfactualExplainer
from src.xai.shap_explainer import ShapActionExplainer

from .loaders import (
    DEFAULT_DQN_CHECKPOINT,
    DEFAULT_PPO_CHECKPOINT,
    ROOT,
    build_policy,
    curriculum_graph,
    list_dqn_checkpoints,
    list_ppo_checkpoints,
    load_background,
    load_dqn_agent,
)
from .results_loader import load_saved_results

app = FastAPI(title="Adaptive Learning XAI GUI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory LRU cache of recent episodes for on-demand SHAP/Counterfactual calls
_EPISODE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_MAX_CACHED_EPISODES = 24


def _cache_episode(episode_id: str, payload: Dict[str, Any]) -> None:
    _EPISODE_CACHE[episode_id] = payload
    _EPISODE_CACHE.move_to_end(episode_id)
    while len(_EPISODE_CACHE) > _MAX_CACHED_EPISODES:
        _EPISODE_CACHE.popitem(last=False)


class EpisodeRequest(BaseModel):
    agent_type: str = "dqn"
    checkpoint: Optional[str] = None
    profile: str = "average"
    seed: int = 11
    use_monitor: bool = True
    horizon: int = Field(default=60, ge=5, le=120)


class ExplainRequest(BaseModel):
    episode_id: str
    step: int = Field(ge=1)
    top_k: int = Field(default=10, ge=3, le=20)


class ComparePolicySpec(BaseModel):
    label: Optional[str] = None
    agent_type: str
    checkpoint: Optional[str] = None


class CompareRequest(BaseModel):
    policies: List[ComparePolicySpec] = Field(min_length=2, max_length=4)
    profile: str = "average"
    seed: int = 11
    use_monitor: bool = True
    horizon: int = Field(default=60, ge=5, le=120)


def _execute_episode_sync(req: EpisodeRequest) -> Dict[str, Any]:
    ckpt = req.checkpoint
    if req.agent_type.lower() in ("dqn", "double_dqn") and not ckpt:
        ckpt = DEFAULT_DQN_CHECKPOINT
    elif req.agent_type.lower() in ("ppo", "maskable_ppo") and not ckpt:
        ckpt = DEFAULT_PPO_CHECKPOINT

    policy, dqn_agent = build_policy(req.agent_type, ckpt, seed=req.seed)
    env = MainLearningEnv(horizon=req.horizon)
    result = run_episode(
        env=env,
        policy=policy,
        profile=req.profile,
        seed=req.seed,
        use_monitor=req.use_monitor,
    )

    trace = result.get("blackboard_trace", [])
    answers_by_step: Dict[int, Dict[str, Any]] = {}
    q_by_step: Dict[int, Dict[str, Any]] = {}
    explanations_by_step: Dict[int, Dict[str, Any]] = {}

    for msg in trace:
        kind = msg.get("kind")
        payload = msg.get("payload", {})
        st = payload.get("step")
        if st is None:
            continue
        if kind == "answer":
            answers_by_step[int(st)] = payload
        elif kind == "action_and_q_values":
            q_by_step[int(st)] = payload
        elif kind == "explanation":
            explanations_by_step[int(st)] = payload

    mastery_history = result.get("mastery_history", [])
    steps_out: List[Dict[str, Any]] = []
    cached_steps: Dict[int, Dict[str, Any]] = {}

    # Track cumulative reward from Blackboard 'reward' messages or episode total
    rewards_by_step: Dict[int, float] = {}
    for msg in trace:
        if msg.get("kind") == "reward":
            p = msg.get("payload", {})
            if "step" in p and "reward" in p:
                rewards_by_step[int(p["step"])] = float(p["reward"])

    # Also read environment step reward from transition_outcome if present
    outcomes_by_step: Dict[int, Dict[str, Any]] = {}
    for msg in trace:
        if msg.get("kind") == "outcome":
            p = msg.get("payload", {})
            if "step" in p:
                outcomes_by_step[int(p["step"])] = p

    cum_r = 0.0
    sorted_steps = sorted(explanations_by_step.keys())
    for step_num in sorted_steps:
        exp = explanations_by_step[step_num]
        q_info = q_by_step.get(step_num, {})
        out_info = outcomes_by_step.get(step_num, {})
        next_ans = answers_by_step.get(step_num + 1, {})

        exec_action = int(exp["executed_action"])
        rec_action = int(exp["recommended_action"])
        topic_id, act_id = decode_action(exec_action)
        topic_name = MAIN_CURRICULUM.topics[topic_id].name
        activity_name = ACTIVITIES[act_id]

        step_reward = float(out_info.get("reward", rewards_by_step.get(step_num, 0.0)))
        cum_r += step_reward
        correct = out_info.get("correct", next_ans.get("correct"))

        # Mastery after this step (index step_num in mastery_history)
        est_mastery = (
            mastery_history[step_num]
            if step_num < len(mastery_history)
            else mastery_history[-1]
        )

        # Top alternative actions (for DQN when Q-values exist)
        top_alternatives = []
        q_vals = q_info.get("q_values")
        mask = exp.get("action_mask") or q_info.get("action_mask")
        if q_vals is not None and mask is not None:
            q_arr = np.asarray([v if v is not None else -1e9 for v in q_vals], dtype=float)
            m_arr = np.asarray(mask, dtype=bool)
            valid_idx = np.flatnonzero(m_arr)
            valid_sorted = valid_idx[np.argsort(-q_arr[valid_idx])]
            for aid in valid_sorted[:5]:
                t2, a2 = decode_action(int(aid))
                top_alternatives.append({
                    "action_id": int(aid),
                    "label": f"{MAIN_CURRICULUM.topics[t2].name} — {ACTIVITIES[a2]}",
                    "q_value": round(float(q_arr[aid]), 4),
                    "is_chosen": int(aid) == exec_action,
                })

        steps_out.append({
            "step": step_num,
            "recommended_action": rec_action,
            "executed_action": exec_action,
            "topic_id": topic_id,
            "topic_name": topic_name,
            "activity_id": act_id,
            "activity_name": activity_name,
            "action_description": exp["action_description"],
            "forced_revision": bool(exp["forced_revision"]),
            "correct": bool(correct) if correct is not None else None,
            "reward": round(step_reward, 4),
            "cumulative_reward": round(cum_r, 4),
            "estimated_mastery": [round(float(v), 4) for v in est_mastery],
            "avg_mastery": round(float(np.mean(est_mastery)), 4),
            "action_mask": [bool(x) for x in mask] if mask is not None else None,
            "text": exp["text"],
            "q_head_explanation": exp.get("q_head_explanation"),
            "top_alternatives": top_alternatives,
        })

        cached_steps[step_num] = {
            "executed_action": exec_action,
            "decision_observation": exp.get("decision_observation"),
            "action_mask": exp.get("action_mask"),
        }

    # If step rewards weren't on blackboard messages, scale from cumulative_reward cleanly
    total_ep_r = float(result["cumulative_reward"])
    if steps_out and abs(cum_r) < 1e-9 and abs(total_ep_r) > 1e-6:
        steps_out[-1]["cumulative_reward"] = round(total_ep_r, 4)

    episode_id = uuid.uuid4().hex[:12]
    _cache_episode(episode_id, {
        "agent_type": req.agent_type,
        "checkpoint": ckpt,
        "feature_names": list(env.feature_names),
        "steps": cached_steps,
        "has_dqn_agent": dqn_agent is not None,
    })

    return {
        "episode_id": episode_id,
        "agent_type": req.agent_type,
        "checkpoint": ckpt,
        "profile": req.profile,
        "seed": req.seed,
        "use_monitor": req.use_monitor,
        "initial_mastery": mastery_history[0] if mastery_history else [],
        "metrics": {
            "final_mastery_mean": round(float(result["final_mastery_mean"]), 4),
            "learning_gain": round(float(result["learning_gain"]), 4),
            "cumulative_reward": round(total_ep_r, 4),
            "steps_to_80_mastery": int(result["steps_to_80_mastery"]),
            "prereq_violation_rate": round(float(result["prereq_violation_rate"]), 4),
            "frustration_rate": round(float(result["frustration_rate"]), 4),
            "forced_revisions": int(result["forced_revisions"]),
            "total_steps": len(steps_out),
        },
        "final_mastery_by_topic": [round(float(v), 4) for v in result["final_mastery"]],
        "steps": steps_out,
    }


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "topics": len(MAIN_CURRICULUM.topics),
        "actions": len(MAIN_CURRICULUM.topics) * len(ACTIVITIES),
    }


@app.get("/api/metadata")
def metadata() -> Dict[str, Any]:
    graph = curriculum_graph()
    dqn_ckpts = list_dqn_checkpoints()
    ppo_ckpts = list_ppo_checkpoints()
    return {
        **graph,
        "agents": [
            {"id": "dqn", "label": "Double DQN", "needs_checkpoint": True, "checkpoints": dqn_ckpts, "default_checkpoint": DEFAULT_DQN_CHECKPOINT if DEFAULT_DQN_CHECKPOINT in dqn_ckpts else (dqn_ckpts[0] if dqn_ckpts else None)},
            {"id": "ppo", "label": "MaskablePPO", "needs_checkpoint": True, "checkpoints": ppo_ckpts, "default_checkpoint": DEFAULT_PPO_CHECKPOINT if DEFAULT_PPO_CHECKPOINT in ppo_ckpts else (ppo_ckpts[0] if ppo_ckpts else None)},
            {"id": "rule_based", "label": "Rule-Based Heuristic", "needs_checkpoint": False, "checkpoints": [], "default_checkpoint": None},
            {"id": "greedy", "label": "Greedy Weakest", "needs_checkpoint": False, "checkpoints": [], "default_checkpoint": None},
            {"id": "random", "label": "Random Valid", "needs_checkpoint": False, "checkpoints": [], "default_checkpoint": None},
            {"id": "fixed_path", "label": "Fixed Curriculum Path", "needs_checkpoint": False, "checkpoints": [], "default_checkpoint": None},
        ],
    }


@app.post("/api/episode")
async def run_episode_endpoint(req: EpisodeRequest) -> Dict[str, Any]:
    try:
        return await run_in_threadpool(_execute_episode_sync, req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _explain_shap_sync(req: ExplainRequest) -> Dict[str, Any]:
    ep = _EPISODE_CACHE.get(req.episode_id)
    if ep is None:
        raise KeyError("Episode expired or not found — please run the episode again.")
    if not ep["has_dqn_agent"]:
        raise ValueError("SHAP explanations are only available for Double DQN checkpoints.")
    step_data = ep["steps"].get(req.step)
    if step_data is None or step_data["decision_observation"] is None:
        raise KeyError(f"Observation for step {req.step} was not found.")

    agent = load_dqn_agent(ep["checkpoint"])
    bg = load_background(ep["checkpoint"])
    obs = np.asarray(step_data["decision_observation"], dtype=np.float32)

    explainer = ShapActionExplainer(
        agent=agent,
        feature_names=ep["feature_names"],
        background_observations=bg,
    )
    try:
        res = explainer.explain(obs, int(step_data["executed_action"]), top_k=req.top_k)
    finally:
        explainer.close()
    return res


@app.post("/api/explain/shap")
async def explain_shap_endpoint(req: ExplainRequest) -> Dict[str, Any]:
    try:
        return await run_in_threadpool(_explain_shap_sync, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _explain_counterfactual_sync(req: ExplainRequest) -> Dict[str, Any]:
    ep = _EPISODE_CACHE.get(req.episode_id)
    if ep is None:
        raise KeyError("Episode expired or not found — please run the episode again.")
    if not ep["has_dqn_agent"]:
        raise ValueError("Counterfactual explanations are only available for Double DQN checkpoints.")
    step_data = ep["steps"].get(req.step)
    if step_data is None or step_data["decision_observation"] is None or step_data["action_mask"] is None:
        raise KeyError(f"Observation/mask for step {req.step} was not found.")

    agent = load_dqn_agent(ep["checkpoint"])
    bg = load_background(ep["checkpoint"])
    obs = np.asarray(step_data["decision_observation"], dtype=np.float32)
    mask = np.asarray(step_data["action_mask"], dtype=bool)

    shap_exp = ShapActionExplainer(agent=agent, feature_names=ep["feature_names"], background_observations=bg)
    try:
        shap_res = shap_exp.explain(obs, int(step_data["executed_action"]), top_k=10)
    finally:
        shap_exp.close()

    cf_exp = CounterfactualExplainer(agent=agent, feature_names=ep["feature_names"], background_observations=bg)
    cf_res = cf_exp.explain(obs, mask, shap_res["top_features"])
    return cf_res


@app.post("/api/explain/counterfactual")
async def explain_counterfactual_endpoint(req: ExplainRequest) -> Dict[str, Any]:
    try:
        return await run_in_threadpool(_explain_counterfactual_sync, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _compare_sync(req: CompareRequest) -> Dict[str, Any]:
    items = []
    for spec in req.policies:
        ep_res = _execute_episode_sync(EpisodeRequest(
            agent_type=spec.agent_type,
            checkpoint=spec.checkpoint,
            profile=req.profile,
            seed=req.seed,
            use_monitor=req.use_monitor,
            horizon=req.horizon,
        ))
        label = spec.label or spec.agent_type.upper()
        items.append({
            "label": label,
            "agent_type": spec.agent_type,
            "checkpoint": ep_res["checkpoint"],
            "metrics": ep_res["metrics"],
            "final_mastery_by_topic": ep_res["final_mastery_by_topic"],
            "avg_mastery_curve": [s["avg_mastery"] for s in ep_res["steps"]],
            "reward_curve": [s["cumulative_reward"] for s in ep_res["steps"]],
        })
    return {
        "profile": req.profile,
        "seed": req.seed,
        "horizon": req.horizon,
        "topic_names": MAIN_CURRICULUM.names,
        "results": items,
    }


@app.post("/api/compare")
async def compare_endpoint(req: CompareRequest) -> Dict[str, Any]:
    try:
        return await run_in_threadpool(_compare_sync, req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/results")
def results_endpoint() -> Dict[str, Any]:
    return load_saved_results()


# Serve saved figures and the offline frontend SPA
if (ROOT / "results").is_dir():
    app.mount("/results-img", StaticFiles(directory=str(ROOT / "results")), name="results-img")
app.mount("/root-img", StaticFiles(directory=str(ROOT)), name="root-img")

FRONTEND_DIR = ROOT / "gui" / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
