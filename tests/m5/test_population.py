"""Tests for policy-checkpoint discovery in the population runner."""
from pathlib import Path

from src.multiagent.population.run_population import _ppo_checkpoints


def test_ppo_discovery_accepts_only_named_final_checkpoints(tmp_path):
    """Exclude hyperparameter, ablation, latest, and unknown-policy checkpoints."""
    names = (
        "ppo_mixed_seed0_lr1_final.zip",
        "ppo_fast_seed1_cfg_final.zip",
        "ppo_hp_mixed_seed0_cfg_final.zip",
        "ppo_abl_mixed_seed0_cfg_final.zip",
        "ppo_mixed_seed0_cfg_latest.zip",
        "ppo_average_seed0_cfg_final.zip",
    )
    for name in names:
        (tmp_path / name).touch()

    found = _ppo_checkpoints(Path(tmp_path))

    assert [row[3].name for row in found] == [
        "ppo_fast_seed1_cfg_final.zip",
        "ppo_mixed_seed0_lr1_final.zip",
    ]
