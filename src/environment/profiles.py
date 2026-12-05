"""Student profiles.

Two families are provided because the two source documents ask for different
profiles (see docs/ASSUMPTIONS_AND_DIFFERENCES.md):

* Phase One (main 20-topic environment): fast, slow, forgetful, careless
  (+ "average" as a neutral reference). They are expressed as MULTIPLIERS on
  the population BKT parameters, so recalibrating on ASSISTments moves every
  profile consistently.
* Proposal's tabular 243-state StudentEnv: fast, average,
  slow_forgetful. The original tabular profile values are retained as
  multipliers around each topic's calibrated BKT learning and forgetting rates.
  This keeps student-to-student differences while using skill-level estimates.

Member 5 creates new profiles by passing a plain dict to the environment
constructor (``profile={...}``) or by calling ``make_main_profile``; no core
code needs to change.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional

from .config import load_population_params

# ---------------------------------------------------------------------------
# Phase One profiles: multipliers on population parameters + IRT/behaviour
# ---------------------------------------------------------------------------
MAIN_PROFILE_SPECS: Dict[str, Dict[str, float]] = {
    #               learn  forget prior  slip  guess  ability mismatch resp_time
    "fast":      dict(learn_mult=1.6, forget_mult=0.5, prior_mult=1.5, slip_mult=0.8, guess_mult=1.0,
                      ability=0.8, mismatch_sensitivity=0.6, response_time=0.8),
    "slow":      dict(learn_mult=0.6, forget_mult=1.0, prior_mult=0.6, slip_mult=1.0, guess_mult=1.0,
                      ability=-0.7, mismatch_sensitivity=1.2, response_time=1.4),
    "forgetful": dict(learn_mult=1.0, forget_mult=3.0, prior_mult=1.0, slip_mult=1.0, guess_mult=1.0,
                      ability=0.0, mismatch_sensitivity=0.9, response_time=1.0),
    "careless":  dict(learn_mult=1.0, forget_mult=1.0, prior_mult=1.0, slip_mult=2.5, guess_mult=1.3,
                      ability=0.2, mismatch_sensitivity=0.9, response_time=0.7),
    "average":   dict(learn_mult=1.0, forget_mult=1.0, prior_mult=1.0, slip_mult=1.0, guess_mult=1.0,
                      ability=0.0, mismatch_sensitivity=1.0, response_time=1.0),
}
PHASE_ONE_PROFILES = ("fast", "slow", "forgetful", "careless")

# keys every resolved main-environment profile dict contains
MAIN_PROFILE_KEYS = ("learn_rate", "forget_rate", "initial_mastery", "slip", "guess",
                     "ability", "mismatch_sensitivity", "response_time")


def make_main_profile(name: str = "average", population: Optional[Mapping] = None,
                      **overrides) -> Dict[str, float]:
    """Resolve a named Phase One profile into absolute parameters.

    ``population`` defaults to the calibrated parameters (or the labelled
    synthetic fallback). Keyword ``overrides`` replace any resolved value.
    """
    if name not in MAIN_PROFILE_SPECS:
        raise KeyError(f"unknown profile {name!r}; known: {sorted(MAIN_PROFILE_SPECS)}")
    pop = dict(population) if population is not None else load_population_params()
    spec = MAIN_PROFILE_SPECS[name]
    profile = {
        "name": name,
        "learn_rate": min(0.95, pop["learn"] * spec["learn_mult"]),
        "forget_rate": min(0.95, pop["forget"] * spec["forget_mult"]),
        "initial_mastery": min(0.6, pop["prior"] * spec["prior_mult"]),
        "slip": min(0.45, pop["slip"] * spec["slip_mult"]),
        "guess": min(0.45, pop["guess"] * spec["guess_mult"]),
        "ability": spec["ability"],
        "mismatch_sensitivity": spec["mismatch_sensitivity"],
        "response_time": spec["response_time"],
        "population_source": pop.get("source", "unknown"),
    }
    profile.update(overrides)
    return profile


def validate_main_profile(profile: Mapping) -> Dict[str, float]:
    """Check a user-supplied profile dict; fill missing keys from 'average'."""
    base = make_main_profile("average")
    out = dict(base)
    out["name"] = "custom"
    unknown = set(profile) - set(base) - {"name", "randomize"}
    if unknown:
        raise KeyError(f"unknown profile keys {sorted(unknown)}; allowed: {sorted(MAIN_PROFILE_KEYS)}")
    out.update(profile)
    for key in ("learn_rate", "forget_rate", "initial_mastery", "slip", "guess"):
        if not 0.0 <= float(out[key]) <= 1.0:
            raise ValueError(f"profile {key}={out[key]} must be a probability in [0, 1]")
    if out["slip"] + out["guess"] >= 1.0:
        raise ValueError("slip + guess must be < 1 (otherwise answers carry no information)")
    if out["mismatch_sensitivity"] < 0 or out["response_time"] <= 0:
        raise ValueError("mismatch_sensitivity must be >= 0 and response_time > 0")
    return out


# ---------------------------------------------------------------------------
# Tabular profiles scale the calibrated per-skill rates around the average profile.
# ---------------------------------------------------------------------------
# learn_rate          : reference profile value; scales each calibrated skill T_k
#                       relative to the average profile (0.50); scalar fallback if no row
# forget_rate         : reference profile value; scales each calibrated skill F_k
#                       relative to the average profile (0.02); scalar fallback if no row
# mismatch_sensitivity: how fast learning efficiency falls when difficulty is off the student's ideal
# challenge_offset    : shifts the target difficulty = level + offset (fast learners like a stretch)
TABULAR_PROFILES: Dict[str, Dict[str, float]] = {
    "fast": dict(learn_rate=0.70, forget_rate=0.00, mismatch_sensitivity=0.5, challenge_offset=0.6),
    "average": dict(learn_rate=0.50, forget_rate=0.02, mismatch_sensitivity=1.0, challenge_offset=0.3),
    "slow_forgetful": dict(learn_rate=0.35, forget_rate=0.06, mismatch_sensitivity=1.5, challenge_offset=0.0),
}
TABULAR_PROFILE_KEYS = ("learn_rate", "forget_rate", "mismatch_sensitivity", "challenge_offset")


def resolve_tabular_profile(profile) -> Dict[str, float]:
    """Accept a profile name or a dict (missing keys default to 'average')."""
    if profile is None:
        profile = "average"
    if isinstance(profile, str):
        if profile not in TABULAR_PROFILES:
            raise KeyError(f"unknown tabular profile {profile!r}; known: {sorted(TABULAR_PROFILES)}")
        out = dict(TABULAR_PROFILES[profile])
        out["name"] = profile
        return out
    unknown = set(profile) - set(TABULAR_PROFILE_KEYS) - {"name"}
    if unknown:
        raise KeyError(f"unknown tabular profile keys {sorted(unknown)}; allowed: {TABULAR_PROFILE_KEYS}")
    out = dict(TABULAR_PROFILES["average"])
    out["name"] = "custom"
    out.update(profile)
    for key in ("learn_rate", "forget_rate"):
        if not 0.0 <= float(out[key]) <= 1.0:
            raise ValueError(f"{key}={out[key]} must be in [0, 1]")
    if out["mismatch_sensitivity"] < 0:
        raise ValueError("mismatch_sensitivity must be >= 0")
    return out
