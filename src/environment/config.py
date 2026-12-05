"""Central configuration for Member 1's environments.

Every number that a teammate may want to change lives here (one Python config
file, as required by the Task Distribution "Logging" row). Environments accept
overrides through their constructors, so nobody has to edit this file to run an
experiment.

Seed policy (Phase One, Section 5 "Evaluation"):
    * TRAIN students       : 500 students, seeds TRAIN_SEED_BASE + i
    * VALIDATION students  : 200 students, used ONLY for reward tuning
    * TEST students        : 200 unseen students, used for final validation
    * RUN seeds            : 5 independent random seeds for agents/experiments
    * CALIBRATION seed     : the student-level train/test split of ASSISTments
The bases are far apart so the three populations never share a seed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Optional
import json

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
CALIBRATION_SEED: int = 42
TRAIN_SEED_BASE: int = 10_000
VALIDATION_SEED_BASE: int = 20_000
TEST_SEED_BASE: int = 30_000
N_TRAIN_STUDENTS: int = 500
N_VALIDATION_STUDENTS: int = 200
N_TEST_STUDENTS: int = 200
RUN_SEEDS: tuple = (0, 1, 2, 3, 4)


def student_seeds(split: str, n: Optional[int] = None) -> list:
    """Return the list of per-student seeds for 'train', 'validation' or 'test'."""
    table = {
        "train": (TRAIN_SEED_BASE, N_TRAIN_STUDENTS),
        "validation": (VALIDATION_SEED_BASE, N_VALIDATION_STUDENTS),
        "test": (TEST_SEED_BASE, N_TEST_STUDENTS),
    }
    if split not in table:
        raise ValueError(f"unknown split {split!r}; use train/validation/test")
    base, default_n = table[split]
    n = default_n if n is None else n
    return [base + i for i in range(n)]


# ---------------------------------------------------------------------------
# Main (Phase One) environment
# ---------------------------------------------------------------------------
@dataclass
class RewardWeights:
    """Weights of the Phase One reward

    r_t = alpha*dmastery + beta*1[mastered>=0.85] - lambda*time_cost
          - delta*1[P(success) outside band] - eta*prereq_violation

    Default values are the ones selected by experiments/reward_tuning.py on
    the VALIDATION population (see results/reward_tuning_summary.json).
    """

    alpha: float = 20.0     # learning gain on the hidden assessment
    beta: float = 2.0       # one-time bonus when a topic first reaches 0.85
    lam: float = 0.15        # selected by the updated validation-population grid
    delta: float = 0.25      # challenge-band violation
    eta: float = 1.0        # prerequisite violation

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class MainEnvConfig:
    """Configuration of the 20-topic Gymnasium environment (Phase One)."""

    horizon: int = 60                      # learning steps per episode
    gamma: float = 0.95                    # discount (documented for agents)
    mastery_threshold: float = 0.85        # topic "mastered"
    prereq_threshold: float = 0.60         # estimated mastery needed on each prerequisite
    prereq_threshold_overrides: Dict[int, float] = field(default_factory=dict)
    success_band: tuple = (0.40, 0.85)     # challenge band for P(success)
    obs_mode: str = "compact"              # "compact" (3N+3) or "full" (5N+6)
    invalid_action_mode: str = "penalize"  # "penalize" | "raise"
    assessment_mode: str = "expected"      # "expected" (noise free) | "sampled"
    assessment_items: int = 10             # items per topic when sampled
    reward: RewardWeights = field(default_factory=RewardWeights)
    # once-per-topic mastery bonus (anti-farming modification, see docs)
    bonus_once_per_topic: bool = True
    # profile sampling: None -> mixture of the 4 Phase One profiles
    profile_mix: Optional[Dict[str, float]] = None
    # Continuous mastery prior calibrated on validation split (not ASSISTments BKT P(L0)).
    tracer_initial_mastery_prior: float = 0.55
    randomize_profile: bool = True         # jitter profile parameters per student
    accuracy_ewma: float = 0.3             # weight of the newest answer in recent accuracy


# ---------------------------------------------------------------------------
# Tabular (Task Distribution) environment
# ---------------------------------------------------------------------------
@dataclass
class TabularRewardConfig:
    """Reward of the 243-state StudentEnv (Phase One 5-topic tabular check).

    The example values of the Task Distribution are kept (+5, -1, -2, +20).
    Two terms are added and documented in docs/ASSUMPTIONS_AND_DIFFERENCES.md:
      * level_loss  : -5 per level lost to forgetting (makes the level reward a
                      telescoping sum, so forget/relearn cycles earn nothing)
      * prereq      : -1 when practising a topic whose prerequisites are not
                      sufficiently mastered (Phase One's eta term)
    """

    level_gain: float = 5.0
    level_loss: float = 5.0
    step_cost: float = 1.0
    mismatch: float = 2.0
    completion: float = 20.0
    prereq: float = 1.0

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class TabularEnvConfig:
    horizon: int = 40               # kept within the proposed tabular episode range
    gamma: float = 0.95
    prereq_level: int = 1           # prerequisite must be at least Medium
    prereq_block_factor: float = 0.25   # learning multiplier when prerequisite not met
    max_learn_prob: float = 0.95
    reward: TabularRewardConfig = field(default_factory=TabularRewardConfig)


# ---------------------------------------------------------------------------
# Population BKT parameters (synthetic fallback or ASSISTments calibration)
# ---------------------------------------------------------------------------
SYNTHETIC_POPULATION_PARAMS: Dict[str, object] = {
    "source": "SYNTHETIC_FALLBACK",
    "note": (
        "Synthetic, hand-chosen values inside the ranges commonly reported for "
        "BKT fits (guess < 0.3, slip < 0.2). They are NOT fitted to data. Run "
        "calibration/calibrate_assistments.py to replace them with ASSISTments "
        "estimates."
    ),
    "prior": 0.10,      # P(L0)
    "learn": 0.20,      # P(T)
    "guess": 0.20,      # P(G)
    "slip": 0.10,       # P(S)
    "forget": 0.05,     # P(F)
    "ability_sd": 1.0,  # IRT student ability spread (Rasch convention)
    "difficulty_scale": 1.0,  # multiplier on curriculum item difficulties
}

CALIBRATED_PARAMS_PATH = PACKAGE_ROOT / "data" / "m1" / "calibration" / "assistments_population_params.json"


def load_population_params(path: Optional[Path] = None, allow_fallback: bool = True) -> Dict[str, object]:
    """Load calibrated population BKT/IRT parameters.

    If ``path`` (default: the calibration output) does not exist and
    ``allow_fallback`` is True, the clearly labelled synthetic fallback is
    returned. The returned dict always contains a ``source`` key so results
    can be traced back to real or synthetic parameters.
    """
    path = Path(path) if path is not None else CALIBRATED_PARAMS_PATH
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            params = json.load(fh)
        merged = dict(SYNTHETIC_POPULATION_PARAMS)
        merged.update(params)
        return merged
    if not allow_fallback:
        raise FileNotFoundError(f"calibrated parameters not found at {path}")
    return dict(SYNTHETIC_POPULATION_PARAMS)


CALIBRATED_PER_SKILL_PATH = PACKAGE_ROOT / "data" / "m1" / "calibration" / "per_skill_bkt_params.csv"


def load_per_skill_params(path: Optional[Path] = None) -> Dict[str, Dict[str, float]]:
    """Load per-skill BKT parameters from the calibration CSV.

    Returns a dict mapping skill_name -> {prior, learn, guess, slip, forget}.
    If the CSV is missing, returns an empty dict (callers fall back to population params).
    """
    import csv
    path = Path(path) if path is not None else CALIBRATED_PER_SKILL_PATH
    if not path.exists():
        return {}
    result = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = row["skill_name"]
            result[name] = {
                "prior":  float(row["prior"]),
                "learn":  float(row["learns"]),
                "guess":  float(row["guesses"]),
                "slip":   float(row["slips"]),
                "forget": float(row["forgets"]),
            }
    return result
