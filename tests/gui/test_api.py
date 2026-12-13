"""FastAPI API tests for the Adaptive Learning XAI GUI backend."""
from __future__ import annotations

import asyncio
import httpx

from gui.backend.app import app


async def _req(method: str, path: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(method, path, **kwargs)


def _call(method: str, path: str, **kwargs) -> httpx.Response:
    return asyncio.run(_req(method, path, **kwargs))


def test_health_and_metadata():
    r = _call("GET", "/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["topics"] == 20
    assert data["actions"] == 80

    m = _call("GET", "/api/metadata")
    assert m.status_code == 200
    meta = m.json()
    assert len(meta["nodes"]) == 20
    assert len(meta["edges"]) == 21
    assert any(a["id"] == "dqn" for a in meta["agents"])
    assert any(a["id"] == "ppo" for a in meta["agents"])


def test_short_episode_and_explanations():
    ep_res = _call("POST", "/api/episode", json={
        "agent_type": "dqn",
        "profile": "average",
        "seed": 11,
        "use_monitor": True,
        "horizon": 8,
    })
    assert ep_res.status_code == 200
    ep = ep_res.json()
    assert ep["metrics"]["total_steps"] == 8
    assert len(ep["steps"]) == 8
    assert ep["steps"][0]["q_head_explanation"] is not None
    assert len(ep["steps"][0]["top_alternatives"]) >= 1

    # On-demand SHAP
    shap_res = _call("POST", "/api/explain/shap", json={
        "episode_id": ep["episode_id"],
        "step": 1,
        "top_k": 5,
    })
    assert shap_res.status_code == 200
    shap_data = shap_res.json()
    assert len(shap_data["top_features"]) == 5

    # On-demand Counterfactual
    cf_res = _call("POST", "/api/explain/counterfactual", json={
        "episode_id": ep["episode_id"],
        "step": 1,
        "top_k": 5,
    })
    assert cf_res.status_code == 200
    assert "found" in cf_res.json()


def test_missing_checkpoint_friendly_error():
    r = _call("POST", "/api/episode", json={
        "agent_type": "dqn",
        "checkpoint": "nonexistent_ckpt.pt",
        "profile": "average",
        "seed": 1,
        "horizon": 6,
    })
    assert r.status_code == 404
    assert "Checkpoint not found" in r.json()["detail"]


def test_compare_and_results():
    cmp_res = _call("POST", "/api/compare", json={
        "policies": [
            {"label": "Double DQN", "agent_type": "dqn"},
            {"label": "Rule-Based", "agent_type": "rule_based"},
            {"label": "Random Valid", "agent_type": "random"},
        ],
        "profile": "fast",
        "seed": 5,
        "horizon": 8,
    })
    assert cmp_res.status_code == 200
    cmp_data = cmp_res.json()
    assert len(cmp_data["results"]) == 3
    assert len(cmp_data["topic_names"]) == 20

    res = _call("GET", "/api/results")
    assert res.status_code == 200
    body = res.json()
    assert body["headlines"]["dqn_vs_ppo"]["welch_p"] == "0.153"
    assert len(body["figures"]) >= 1
