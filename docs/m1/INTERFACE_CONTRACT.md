# Interface Contract — Member 1 Environments

Version: 1.0

Author: Member 1 (Environment & MDP Architect)

---

## 1. StudentEnv — 5-topic tabular environment

```python
from src.environment import StudentEnv

env = StudentEnv(profile="average", seed=0, horizon=40)
```

### Constructor parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| profile | str or dict | "average" | "fast", "average", "slow_forgetful", or dict |
| seed | int or None | None | RNG seed |
| horizon | int | 40 | Max steps per episode |

### Methods

| Method | Signature | Returns | Notes |
|--------|-----------|---------|-------|
| `reset` | `(seed=None, state=None)` | `int` | state ∈ [0, 242] |
| `step` | `(action: int)` | `(int, float, bool, dict)` | (s′, r, done, info) |
| `get_model` | `()` | `(P, R)` | P, R: ndarray shape (243,15,243) |
| `encode_state` | `(levels: list[int])` | `int` | base-3 encoding |
| `decode_state` | `(state: int)` | `list[int]` | length-5 list |
| `encode_action` | `(topic, difficulty)` | `int` | topic∈[0,4] diff∈[0,2] |
| `decode_action` | `(action: int)` | `(int, int)` | (topic, difficulty) |

### Info dict keys

| Key | Type | Description |
|-----|------|-------------|
| `terminated` | bool | All 5 topics at level 2 |
| `truncated` | bool | Horizon reached |
| `levels` | list[int] | Current topic levels |

### Properties

| Name | Value |
|------|-------|
| `n_states` | 243 |
| `n_actions` | 15 |
| `terminal_state` | 242 |
| `horizon` | 40 (default) |

---

## 2. MainLearningEnv — 20-topic Gymnasium environment

```python
from src.environment import MainLearningEnv
import gymnasium as gym

env = MainLearningEnv(profile="average")
# or
env = gym.make("AdaptiveLearningPath-v0")
```

### Constructor parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| profile | str, dict, or None | None | Student profile; None samples from the default mixture |
| forgetting | bool | True | Enable mastery forgetting in the simulator and tracer |
| prereq_threshold | float | 0.6 | Unlock threshold |
| obs_mode | str | "compact" | "compact" (63 features) or "full" (106 features) |
| invalid_action_mode | str | "penalize" | "penalize" or "raise" |

### Gymnasium interface

```python
obs, info = env.reset(seed=0, options={"profile": "fast"})
obs, reward, terminated, truncated, info = env.step(action)
mask = env.action_masks()   # bool array shape (80,)
snap = env.blackboard(info, reward)     # BlackboardSnapshot
```

### Observation space

`Box(0, 1, shape=(63,))` with obs_mode="compact" (default):

| Slice | Dim | Description |
|-------|-----|-------------|
| `[0:20]` | 20 | Estimated mastery p̂ per topic |
| `[20:40]` | 20 | Recent accuracy EWMA |
| `[40:60]` | 20 | Retention exp(−Δt/stability) |
| `[60]` | 1 | Last activity type (0–1) |
| `[61]` | 1 | Step / horizon fraction |
| `[62]` | 1 | Frustration indicator |

The reset info includes the resolved student profile. For evaluation, ground-truth mastery is available in step info under `hidden`.

In sampled assessment mode, the sampled score contributes to mastery gain. The first-mastery bonus is confirmed against the expected hidden score.

### Info dict keys (step)

| Key | Type | Description |
|-----|------|-------------|
| `hidden` | dict | Ground-truth mastery (eval only) |
| `reward_components` | dict | Unweighted terms; signed weighted contributions are in `weighted_components` |
| `action_mask` | ndarray[bool] | 80 valid-action flags; candidate topics are also in the Blackboard |
| `alerts` | list[str] | Frustration / stagnation warnings |

### Blackboard snapshot

```python
from src.environment.interface import BlackboardSnapshot

snap = env.blackboard(info, reward)
snap.step                           # int
snap.assessment.estimated_mastery   # list[float], length 20
snap.curriculum.candidate_topics    # list[int]
snap.curriculum.action_mask         # list[bool], length 80
snap.progress.alerts                # list[str]
```

---

## 3. Shared conventions

- **Seeds:** calibration=42, train base=10000 (500 students), validation=20000 (200), test=30000 (200)
- **Tabular difficulty codes:** 0=Easy, 1=Medium, 2=Hard. **Main activity codes:** 0=Lesson, 1=Easy practice, 2=Hard practice, 3=Revision.
- **Topics (tabular):** 0=Addition Whole Numbers, 1=Multiplication and Division Integers, 2=Equation Solving Two or Fewer Steps, 3=Finding Percents, 4=Proportion; prerequisites: 0→1→2→3→4
- **Action encoding:** `action_id = topic * 4 + activity` (main); `topic * 3 + difficulty` (tabular)

The old tabular contract used 81 states, 12 actions, and terminal state 80. This proposal-aligned release changes those dimensions to 243, 15, and 242. Agents must allocate tables and consume P/R using `env.n_states` and `env.n_actions`; their state/action meanings and signatures remain unchanged.

## 4. Integration notes

- In compact observations, the retention features summarize recency. Use the same observation mode for training and evaluation. Full mode includes separate attempt and elapsed-time features.
- Each tabular profile has its own transition model. The Learn and Forget settings scale the per-skill calibrated rates relative to the Average profile. For finite-horizon DP, use the episode horizon as a separate stage index with zero continuation at the last stage.
- The hidden simulator uses profile-adjusted population parameters. The tracer uses per-skill calibration and starts with a separate continuous prior of 0.55. The simulator caps starting mastery at 0.60. Most named profiles reach this cap before randomization, so their differences also come from learning, forgetting, and answer behavior.
- For the no-forgetting ablation, pass `forgetting=False` to disable mastery decay in the simulator and tracer. The retention clock still tracks time since practice.
- Use `reward_components` or `weighted_components` in the Progress Monitor instead of recomputing reward. The tabular reward also penalizes forgetting and unmet prerequisites. The main environment pays the expected-score mastery bonus once per topic by default.
- Keep true mastery in evaluation logs. The independent tracer evaluation measured MAE 0.105 and correlation 0.697. See the [validation summary](../../results/m1/validation_summary.json) for the scope and comparison.
