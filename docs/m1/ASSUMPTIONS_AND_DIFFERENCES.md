# Assumptions and Differences from Phase 1 Proposal

## 1. Exactly two environments

**Decision:** The package exposes two named environments: `StudentEnv` (5-topic tabular toy) and `MainLearningEnv` (20-topic Gymnasium environment). No separate `ToyStudentEnv` is created.

**Rationale:**  
- The Phase One proposal specifies a 20-topic, 80-action main environment and a 5-topic tabular Q-learning sanity-check version.
- `StudentEnv` also exports exact transition and reward matrices for DP and Monte Carlo team integration.
- The generic `DiscreteStudentEnv` is a shared implementation base, not an additional named environment.

The Task Distribution document used a 4-topic tabular contract. The implementation follows the professor-submitted proposal for the toy size. This changes the tabular interface dimensions from `(81 states, 12 actions, terminal 80)` to `(243 states, 15 actions, terminal 242)`. Team agents must derive dimensions from the environment properties rather than fixed constants.

---

## 3. POMDP, not MDP

`MainLearningEnv` is strictly a POMDP. The true mastery `m` is hidden; the agent sees only the Knowledge Tracer estimate `p̂`. Ground truth is in `info["hidden"]` for evaluation only. Members 4–5 must not use `info["hidden"]` during training.

---

## 4. Reward decomposition (anti-hacking)

The raw mastery reward `α·Δm` is modified:

| Modification | Purpose |
|-------------|---------|
| Bonus capped once per topic per episode | Prevents "easy_farmer" (infinite easy practice on a mastered topic) |
| ZPD penalty when P ∉ [0.4, 0.85] | Discourages drilling topics that are too easy or too hard |
| Prerequisite penalty | Discourages skipping the DAG order |
| Time cost per step | Encourages efficient paths |

Reward weights are selected on the validation split only. The 243-configuration run over 200 students per policy selected α=20, β=2, λ=0.15, δ=0.25, η=1, with rank alignment 0.817 and a 0.410 margin over the strongest of five designated hand-coded exploit probes. random-valid is a legitimate policy baseline and participates in rank alignment; it is not an exploit constraint. On 200 independent test seeds, the fixed zpd_tutor heuristic returned 24.818 versus 19.232 for random-valid. Paired tutor-minus-random return was 5.587 +/- 2.361, and paired hidden mastery gain was 0.125 +/- 0.099 (95% CI half-widths). This resolves the earlier negative comparison for these weights and policies; it is not a claim about all learned agents. A validation-only 2x2 ablation isolated the combined change: under the old prior/time weight, discounted tutor/random-valid return was 0.413/0.455 and mastery gain was 1.055/1.123; under the selected prior/time weight it was 8.812/6.365 and gain was 1.339/1.238. The ablation CSVs and figure are included. This shows the prior affected tutor decisions and lower time cost changed the reward's sensitivity to lesson-heavy episodes.

---

## 5. Observation aggregation

The compact observation (63 dimensions) omits raw correct/incorrect history and uses:
- EWMA of recent accuracy (forgetting-aware)
- Retention decay exp(−Δt/stability) instead of raw time counter
- Frustration indicator (derived from recent incorrect streak)

This matches the Phase 1 spec requirement for a "rich but compact" observable state.

---

## 6. Calibration parameters

The saved pyBKT fit is based on ASSISTments Skill Builder 2009–2010. All 20 unique MainLearningEnv topics (including the five-topic StudentEnv subset) have exact-name rows. The saved parameter table contains 30 skills; the current cleaning code keeps skills with at least 50 distinct students, sorts by student coverage, then applies a top-K cap. The output and reproduced cleaning counts establish K=30 for this artifact, but the original reason for that cap and the exact num_fits call were not recorded.

Parameter routing differs by component. MainLearningEnv's hidden StudentSimulator receives population medians modified by the selected profile; the simulator's initial mastery, learn/forget rates, and guess/slip response asymptotes come from that profile. Its KnowledgeTracer maps exact-name rows into per-topic prior, learn, guess, slip, and forget arrays. Guess/slip shape its answer likelihood, learn controls its belief transition, and forget/prior shape its forgetting update. The tracer's continuous initial mastery prior (0.55) is a separate validation-selected parameter, not BKT prior. StudentEnv maps each exact-name row but uses only per-topic learn and forget in its discrete transitions, scaled by tabular-profile multipliers. It has no answer-emission model, so guess/slip do not enter its P/R kernel; the curriculum's continuous difficulty also does not enter that kernel.

For both curricula, topic difficulty is derived at construction from the matched BKT prior with b = (0.5 - prior) * 3, then MainLearningEnv scales b by the saved difficulty_scale=0.485331. This is the project's documented prior-to-difficulty heuristic; it is not a separately fitted per-topic IRT b. The calibration pipeline separately computes empirical Rasch-style skill-difficulty spread from smoothed observed accuracy, along with student-ability spread, to estimate the global scale. Missing rows fail curriculum construction rather than leaving stale difficulty values.

---

## 7. Action mask handling

Invalid actions (locked topics) are handled by the `"penalize"` mode by default (small negative reward). The `"raise"` mode raises `ValueError` and is available for strict evaluation. Members 4–5 using MaskablePPO should call `env.action_masks()` before each step.

---

## 7. Prerequisite graph scope

`StudentEnv` intentionally uses a compressed five-topic chain for finite tabular-algorithm sanity checks. It is not a strict subgraph of `MainLearningEnv`: the toy sequence folds omitted skills into the nearest included prerequisite. Specifically, the toy uses Addition Whole Numbers before Multiplication and Division Integers (the full graph separately models subtraction and integer addition); Multiplication and Division Integers before Equation Solving (the full graph includes Order of Operations All); and Equation Solving before Finding Percents (the full graph models conversion and Percent Of first). Both graphs retain Finding Percents → Proportion. This simplification is a modeling choice for the small MDP, not an assertion that the omitted skills are unnecessary in a complete course.

The broad arithmetic-to-equations and ratio/rate progression is consistent with the official [Common Core mathematics standards](https://corestandards.org/mathematics-standards/) (including grades 6–7 expectations for ratios, percents, unit rates, and equations). Those standards support the general order and connections; they do not empirically validate each exact edge.

## 8. IRT difficulty source

For every topic in both curricula, `b` is derived at import from its exact-name row in `data/m1/calibration/per_skill_bkt_params.csv` using `b = (0.5 - prior) * 3`. The curriculum raises an error if a skill row is missing or its prior is outside [0, 1], preventing stale hand-entered values or silent mismatch. MainLearningEnv passes these difficulties to both `StudentSimulator` and `KnowledgeTracer`, with `difficulty_scale` applied at runtime. Per-skill BKT learning/guess/slip/forget parameters remain separately calibrated. StudentEnv's transition kernel uses its discrete action difficulty plus calibrated BKT learning/forgetting rates; continuous IRT b does not change its P/R model.

## 9. Seeds

| Purpose | Seed |
|---------|------|
| Calibration | 42 |
| Training (500 students) | 10000 |
| Validation (200 students) | 20000 |
| Test (200 students) | 30000 |
| Run seeds (5 repetitions) | 0–4 |


## 10. Knowledge Tracer validation and limits

The tracer used to initialize each continuous-mastery belief at zero, although the simulator's profile-specific continuous mastery starts above zero. Also, the forgetting update had loaded per-skill calibrated rates but applied the scalar population forgetting rate and prior. The update now uses forget_k[k] and prior_k[k]. The continuous initial mastery prior is kept separate from calibrated BKT P(L0); a declared eight-value grid was selected by minimum endpoint MAE on 200 validation students under the original tutor E9 protocol. The selected value is 0.55.

On the independent 200-student E9 test set, legacy zero prior gave MAE=0.4503 and correlation=0.7055; the validation-selected prior gave MAE=0.1047 and correlation=0.6971. A paired fixed-action diagnostic gave MAE 0.5514 to 0.1447 and correlation 0.0434 to 0.0815. The MAE improvement is substantial, but correlation remains weak and did not improve under the primary E9 policy. The controlled diagnostic has only three responses per skill over the 60-step horizon, and the simulator includes student-specific ability/learning/response parameters that the population tracer does not observe. No test data was used to choose the prior, no evaluation target was changed, and no further tuning was attempted.


## Student profile design and scaling

The proposal requires randomized fast, slow, forgetful, and careless profiles for the 20-topic MainLearningEnv. The Task Distribution asks Member 5 for Fast, Average, and Slow/Forgetful profiles through Member 1's parameter-dictionary hook. The implementation therefore has two profile families: four proposal categories plus an Average reference in MainLearningEnv, and three tabular categories (fast, average, slow_forgetful) in StudentEnv.

ASSISTments supplies population medians and per-skill transition estimates, not labels such as fast or careless. The numeric profile multipliers, ability offsets, mismatch sensitivity, response-time factors, and the StudentEnv reference values are hand-set design assumptions. MainLearningEnv resolves the calibrated population medians through those factors; StudentEnv uses each matched skill's fitted learns/forgets multiplied by its profile-to-average ratio.

The MainLearningEnv initial-mastery result is capped at 0.60. With the saved population prior 0.7206, this cap makes the resolved initial mastery 0.60 for average, fast, forgetful, and careless; slow resolves to 0.4324. Thus the fast prior multiplier of 1.5 is saturated and does not raise its initial mastery above Average. This is a documented model limitation/design choice, not a separate calibrated finding. Changing the cap would change student starting states and invalidate the affected profile experiments, so the cap is retained pending an explicit educational rationale decision.

MainLearningEnv randomizes rates, ability, response time, and per-topic initial mastery by default. StudentEnv does not jitter the selected profile parameters; its stochasticity comes from the transition outcomes. Seeds make these choices reproducible. See src/environment/profiles.py and src/environment/student_model.py for the exact factors and jitter distributions.
## Independent audit clarifications

The default hidden assessment is its expected score. Sampled assessment is a diagnostic mode: its clipped finite-item score can be biased near the endpoints and affects the mastery-gain term. The first-mastery bonus uses the expected hidden score so sampling noise cannot pay a bonus. Disabling forgetting stops mastery decay in both the simulator and the tracer; elapsed-practice retention remains observable.

The archived calibration command used --num-fits 2 --max-skills 30. The retained calib_real.log numerically matches the current fitted medians, IRT moments and held-out metrics. The reason for choosing 30 remains undocumented. These records do not require refitting the model.
