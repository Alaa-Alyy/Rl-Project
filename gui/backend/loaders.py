"""Shared checkpoint discovery, caching, and policy/curriculum helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MAIN_CURRICULUM, MAIN_PROFILE_SPECS
from src.environment.encoding import ACTIVITIES
from src.evaluation import (
    FixedPathPolicy,
    GreedyWeakestPolicy,
    RandomValidPolicy,
    RuleBasedPolicy,
)

ROOT = Path(__file__).resolve().parents[2]
DQN_CHECKPOINT_DIR = ROOT / "results" / "m3" / "checkpoints"
PPO_CHECKPOINT_DIR = ROOT / "results" / "m4" / "checkpoints"
QLOG_DIR = ROOT / "results" / "m3" / "q_logs"

DEFAULT_DQN_CHECKPOINT = "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
DEFAULT_PPO_CHECKPOINT = "ppo_mixed_seed0_lr0.0003_n1024_b128_ep10_g0.95_l0.95_c0.2_e0.01_h128x128_final.zip"

_DQN_CACHE: Dict[str, DoubleDQNAgent] = {}
_PPO_CACHE: Dict[str, Any] = {}
_BG_CACHE: Dict[str, np.ndarray] = {}


def list_dqn_checkpoints() -> List[str]:
    if not DQN_CHECKPOINT_DIR.exists():
        return []
    return sorted(p.name for p in DQN_CHECKPOINT_DIR.glob("*.pt") if p.is_file())


def list_ppo_checkpoints() -> List[str]:
    if not PPO_CHECKPOINT_DIR.exists():
        return []
    return sorted(p.name for p in PPO_CHECKPOINT_DIR.glob("ppo_*_final.zip") if p.is_file())


def load_dqn_agent(checkpoint_name: str) -> DoubleDQNAgent:
    path = DQN_CHECKPOINT_DIR / checkpoint_name
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found — choose another seed ({checkpoint_name})")
    key = str(path.resolve())
    if key not in _DQN_CACHE:
        _DQN_CACHE[key] = DoubleDQNAgent.load(str(path), device="cpu")
    return _DQN_CACHE[key]


def load_ppo_model(checkpoint_name: str):
    path = PPO_CHECKPOINT_DIR / checkpoint_name
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found — choose another seed ({checkpoint_name})")
    key = str(path.resolve())
    if key not in _PPO_CACHE:
        from sb3_contrib import MaskablePPO
        _PPO_CACHE[key] = MaskablePPO.load(str(path), device="cpu")
    return _PPO_CACHE[key]


def load_background(checkpoint_name: str) -> np.ndarray:
    stem = Path(checkpoint_name).stem
    qlog_path = QLOG_DIR / f"{stem}.npz"
    if not qlog_path.is_file():
        # Fall back to the default mixed seed0 background if available
        fallback = QLOG_DIR / f"{Path(DEFAULT_DQN_CHECKPOINT).stem}.npz"
        if fallback.is_file():
            qlog_path = fallback
        else:
            raise FileNotFoundError(f"Q-log background not found for {checkpoint_name}")
    key = str(qlog_path.resolve())
    if key not in _BG_CACHE:
        with np.load(qlog_path) as data:
            if "obs" not in data.files:
                raise ValueError("Selected Q-log does not contain 'obs'.")
            _BG_CACHE[key] = data["obs"][:32].astype(np.float32).copy()
    return _BG_CACHE[key]


def build_policy(agent_type: str, checkpoint_name: Optional[str] = None, seed: int = 0) -> Tuple[Any, Optional[DoubleDQNAgent]]:
    """Build a policy following `action = policy.predict(obs, mask); policy.reset()`."""
    kind = agent_type.lower().strip()
    if kind in ("dqn", "double_dqn"):
        ckpt = checkpoint_name or DEFAULT_DQN_CHECKPOINT
        agent = load_dqn_agent(ckpt)
        return DQNPolicy(agent), agent
    if kind in ("ppo", "maskable_ppo"):
        from src.agents.ppo.policy import PPOPolicy
        ckpt = checkpoint_name or DEFAULT_PPO_CHECKPOINT
        model = load_ppo_model(ckpt)
        return PPOPolicy(model, deterministic=True, use_mask=True), None
    if kind == "rule_based":
        return RuleBasedPolicy(), None
    if kind == "greedy":
        return GreedyWeakestPolicy(), None
    if kind == "random":
        return RandomValidPolicy(seed=seed), None
    if kind == "fixed_path":
        return FixedPathPolicy(), None
    raise ValueError(f"Unknown agent type: {agent_type!r}")


def curriculum_graph() -> Dict[str, Any]:
    """Return 20-topic DAG nodes with layered (x, y) coordinates and edges."""
    depth: Dict[int, int] = {}
    for t in MAIN_CURRICULUM.topological_order():
        prereqs = MAIN_CURRICULUM.prerequisites(t)
        depth[t] = 0 if not prereqs else 1 + max(depth[p] for p in prereqs)

    layers: Dict[int, List[int]] = {}
    for tid, d in depth.items():
        layers.setdefault(d, []).append(tid)

    max_d = max(layers.keys()) if layers else 1
    nodes = []
    for d, tids in layers.items():
        n = len(tids)
        for idx, tid in enumerate(tids):
            topic = MAIN_CURRICULUM.topics[tid]
            x = 80.0 + (d / max(1, max_d)) * 740.0
            y = 70.0 + ((idx + 0.5) / max(1, n)) * 380.0
            nodes.append({
                "id": tid,
                "name": topic.name,
                "short_name": topic.name if len(topic.name) <= 22 else topic.name[:20] + "…",
                "prerequisites": list(topic.prerequisites),
                "difficulty": round(float(topic.difficulty), 3),
                "justification": topic.justification,
                "layer": d,
                "x": round(x, 1),
                "y": round(y, 1),
            })
    nodes.sort(key=lambda item: item["id"])
    edges = [{"source": p, "target": t} for p, t in MAIN_CURRICULUM.edges()]
    return {
        "nodes": nodes,
        "edges": edges,
        "activities": list(ACTIVITIES),
        "profiles": list(MAIN_PROFILE_SPECS.keys()),
    }
