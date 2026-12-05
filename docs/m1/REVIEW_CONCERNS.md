# Review Concerns Tracker

**Project reviewed:** `D:\collage\Level_4\first_term\RF\Project\member_1_environment_FINAL`  
**Review coverage:** Step 1; Step 2.1–2.2; C-01 through C-08 implementation/deliverable follow-up.  
**Review mode:** User-authorized C-02 through C-06 changes and verification; C-07/C-08 closure retained.

## Status and severity

- **Open:** a concern is evidenced and still needs a decision or action.
- **Needs Verification:** evidence raises a specific question, but the issue is not confirmed.
- **Resolved:** the concern has been addressed by an explicit decision or verified correction; historical evidence remains here.
- **Importance:** High / Medium / Low reflects project impact, not certainty.

## Concerns

### C-01 — Old Task Distribution dimensions conflict with the submitted Proposal

- **Category:** Document/specification conflict (not a code defect)
- **Importance:** Medium
- **Status:** Resolved by the user's specification hierarchy
- **Evidence:** `RL_Project_Task_Distribution.pdf`, pp. 1–3, describes a four-topic/12-action tabular design and says deep RL is not required in that course plan. The submitted Proposal, p. 2, specifies a 20-topic/80-action main environment with Double DQN and MaskablePPO, plus a five-topic tabular Q-learning sanity-check version.
- **Why it is a concern:** Teammates could take obsolete dimensions or algorithm scope from the task document as project requirements.
- **Handling:** Follow the user's rule: Proposal controls project specifications; Task Distribution is used only for Member 1 responsibilities and deliverables. Communicate current dimensions through the interface contract. Do not edit either source document.
- **Timing:** No implementation change. Keep this resolved interpretation in force during team integration.

### C-02 — Stale Task Distribution label remains in the action-encoding docstring

- **Category:** Documentation note
- **Importance:** Low
- **Status:** Resolved
- **Evidence:** `src/environment/encoding.py`, line 7, labels the tabular environment as “Task Distribution,” although its current five-topic implementation follows the Proposal decision.
- **Why it is a concern:** The label can imply that the old task-document dimensions remain authoritative. It does not change runtime behavior.
- **Suggested resolution:** Rename the docstring heading to describe the current proposal-aligned `StudentEnv` toy MDP.
- **Timing:** Defer to the Action Space / encoding review (Step 7) or environment implementation review (Step 10). No edit without user approval.

### C-03 — Reference list exists, but in-text citations for the educational rationale were not found

- **Category:** Documentation/deliverable traceability
- **Importance:** Medium
- **Status:** Resolved
- **Evidence:** Task Distribution p. 3 requests a short parameter justification with 2–3 cited educational sources. `Environment_Report_M1.docx`, section “6. References” (extracted paragraphs 39–44; DOCX has no source line numbers), lists six sources, including Corbett & Anderson, Baker et al., Feng et al., and Yudelson et al. A read-only scan of report paragraphs and tables found no in-text `[1]`–`[6]` citations connecting those sources to the rationale. `MDP_Specification_M1.pdf` is two pages and does not show a reference section in its extracted text.
- **Why it is a concern:** A bibliography alone may not satisfy a request for cited educational justification; the reader cannot tell which source supports which design choice.
- **Suggested resolution:** Add suitable in-text citations to the relevant rationale and verify the bibliography. Preserve the distinction between literature support and ASSISTments calibration evidence.
- **Timing:** Defer to Step 13 — Final Documentation & Deliverables, after the curriculum and calibration rationale have been reviewed. No edit without user approval.

### C-04 — MDP specification table/diagram completeness needs verification

- **Category:** Deliverable-completeness check
- **Importance:** Medium
- **Status:** Resolved
- **Evidence:** Task Distribution p. 3 asks for an approximately two-page MDP specification with state, action, transition, and reward tables plus a diagram. `MDP_Specification_M1.pdf` is two pages and contains environment dimensions, curriculum/calibration, and reward information. Its extracted text describes transition dynamics in prose; it does not expose a distinct transition table, and the extracted view does not establish whether a required diagram is present.
- **Why it is a concern:** The requested length is met, but the specific table/diagram elements may not all be present. This is not yet a confirmed omission because the PDF contains graphics that require visual checking.
- **Suggested resolution:** Visually inspect both pages against the requested elements; decide whether any missing table or diagram needs to be added.
- **Timing:** Verify during Step 13 document/deliverable review. No edit without user approval.

### C-05 — Main reward results show weak alignment and a random-valid baseline above the tutor

- **Category:** Scientific/experimental limitation and evaluation-design issue
- **Importance:** High
- **Status:** Resolved; improvement verified, limits documented
- **Initial evidence (superseded):** The pre-change report contained alignment 0.600, weak exploit margin, and a run where random-valid return exceeded the tutor. These historical values are retained only to show why C-05 was opened; they are not current outputs.
- **Why it is a concern:** The current evidence does not establish that the tutor outperforms a valid random policy on total return, which affects claims about reward quality and project success.
- **Suggested resolution:** In Step 9 and Step 11, inspect the reward definition, probe protocol, and sensitivity results; report conclusions from rerun evidence and avoid claiming success beyond the measured comparison.
- **Timing:** Defer to Step 9 — Reward Function, then revisit in Step 11 — Testing & Validation. Do not change weights before that review and user approval.

### C-06 — Knowledge Tracer correlation is below the previously stated target

- **Category:** Confirmed implementation mismatch plus scientific/measurement limitation
- **Importance:** Medium
- **Status:** Resolved; accuracy improved, correlation limitation documented
- **Initial evidence (superseded):** The pre-change E9 report contained correlation 0.708 and MAE 0.450; these historical values are retained as the concern baseline, not current results.
- **Why it is a concern:** The agent's estimated knowledge state may differ materially from simulated ground truth, which can affect recommendations and evaluation.
- **Suggested resolution:** Review what the tracer estimates, its calibration/evaluation split, and the target interpretation in Step 5; revisit metrics and experiments in Step 11. Keep observed performance separate from proposed improvements.
- **Timing:** Defer to Step 5 — Student Model / Knowledge Tracer, then Step 11 — Testing & Validation. No code or target change without user approval.

## Review boundary

The review boundary has since advanced: C-07 and C-08 were verified and explicitly accepted as closed by the user. The latest C-02–C-06 implementation and deliverable evidence is recorded in the update below.

After each new review part, append newly evidenced concerns or update existing status/evidence in this file. Preserve prior entries. Implementation changes require user authorization and must stay within the authorized scope.

### C-07 — Shared topics have different prerequisite edges in the two curricula

- **Category:** Curriculum consistency / educational-design verification (not a code defect)
- **Importance:** Medium
- **Status:** Resolved by documented design decision
- **Evidence:** MainLearningEnv retains its full 20-topic dependency graph in `src/environment/curriculum.py:160–188`. StudentEnv deliberately defines a compressed five-topic chain at `src/environment/curriculum.py:190–215`; its exact edges are asserted at `tests/test_encoding.py:82–85`. Structural validation uses topological sorting at `src/environment/curriculum.py:68–96`; MainLearningEnv action masking uses its own graph at `src/environment/gymnasium_env.py:214–226`, covered by `tests/test_action_mask.py:8–42`. Both graphs remain acyclic, with one root each; the full 70-test suite passed.
- **Why it was a concern:** StudentEnv is not an induced subgraph. It folds integer-arithmetic prerequisites into whole-number addition, places equations after integer multiplication/division rather than a separate order-of-operations node, and places Finding Percents after equations rather than a separate percent-conversion/Percent Of sequence.
- **Resolution:** These differences are intentional for the small finite MDP used for tabular-algorithm checks. The full MainLearningEnv graph retains the more detailed prerequisite chain and action gating. The rationale and limitation are documented in `src/environment/curriculum.py:190–195`, `README.md:53–57`, `ASSUMPTIONS_AND_DIFFERENCES.md:54–63`, and the regenerated Word/PDF reports. The broad arithmetic, equation, percent, ratio, and unit-rate progression is consistent with the Common Core mathematics standards for grades 6–7, but those standards do not establish empirical validity for each exact edge. No prerequisite edges were changed.
- **Timing:** Resolved in this authorized C-07 review. No further graph modification is pending.

### C-08 — Hand-entered IRT difficulties diverged from calibrated BKT priors

- **Category:** Confirmed parameter/source-of-truth mismatch
- **Importance:** High for MainLearningEnv response simulation and Knowledge Tracer calibration; no direct effect on StudentEnv's discrete P/R transition kernel
- **Status:** Resolved in implementation; current experiments regenerated
- **Evidence:** `src/environment/curriculum.py:143–152` now loads each matched calibration row and calculates `b=(0.5-prior)*3`, rejecting missing rows and out-of-range priors. Both curriculum builders use this helper (`src/environment/curriculum.py:184–188`, `200–212`). MainLearningEnv passes difficulties to `StudentSimulator` and `KnowledgeTracer` (`src/environment/gymnasium_env.py:122–129`); both apply the configured scale (`src/environment/student_model.py:151–157`, `312–323`). `tests/test_encoding.py:71–79` asserts every topic across both curricula matches the equation at 1e-12 tolerance. The CSV was unchanged.

| MainLearningEnv topic | Old hand-entered b | New b from calibrated prior |
|---|---:|---:|
| Addition Whole Numbers | -0.690000 | -0.690604 |
| Subtraction Whole Numbers | -0.810000 | -0.807947 |
| Addition and Subtraction Integers | -0.890000 | -0.892819 |
| Multiplication and Division Integers | -1.220000 | -1.224008 |
| Addition and Subtraction Fractions | -0.760000 | -0.756643 |
| Addition and Subtraction Positive Decimals | -0.330000 | -0.328099 |
| Order of Operations All | 0.290000 | 0.293634 |
| Exponents | -0.660000 | -0.663085 |
| Ordering Integers | -1.440000 | -1.435501 |
| Ordering Fractions | -0.410000 | -0.408929 |
| Ordering Positive Decimals | -0.760000 | -0.764031 |
| Multiplication Fractions | 0.000000 | -0.115958 |
| Division Fractions | -0.580000 | -0.582733 |
| Conversion of Fraction Decimals Percents | -0.710000 | -0.708959 |
| Absolute Value | -0.200000 | -0.195285 |
| Percent Of | -0.400000 | -0.399810 |
| Finding Percents | 0.280000 | 0.278033 |
| Equation Solving Two or Fewer Steps | 0.470000 | -0.533030 |
| Proportion | -0.170000 | -0.170622 |
| Unit Rate | -0.480000 | -0.981877 |

- **Runtime effect:** The old values were not overwritten by per-skill BKT parameters: `gymnasium_env.py` passed the hard-coded curriculum values into the simulator/tracer, while the BKT CSV supplied separate learning, guess, slip, and forgetting values. StudentEnv uses discrete action difficulty and per-skill learning/forgetting rates; its continuous curriculum `b` values do not enter the tabular transition enumerator.
- **Verification:** Full tests: **70 passed in 26.77 s**, including `test_step_consistent_with_model` (step/get_model consistency), DAG and action-mask checks. E1–E9 rerun for 200 test students per profile; E7 sampled 50,000 transitions (max |z|=1.332). Reward tuning rerun for 200 students per policy and all 243 weight candidates (alignment=0.600; margin=0.06448). Updated validation/tuning CSVs, JSON, figures, Notebook, Word/PDF reports, and ZIP were regenerated. StudentEnv remains 5 topics / 243 states / 15 actions; MainLearningEnv remains 20 topics / 80 actions / 63 observation features.
- **Scientific limitation:** The equation is the project's documented heuristic map from a BKT prior to an IRT difficulty, not a separately fitted item-response difficulty. This change guarantees implementation matches that stated formula; it does not independently validate the heuristic.
- **Timing:** Resolved in this authorized C-08 review; the calibration data itself was not changed.

## Tracker update — C-07 and C-08 implementation review

This update supersedes the earlier review-boundary notes and the prior Step 2.2 status paragraph. C-07 is resolved as an intentional, separately documented compressed toy curriculum; the graph remains acyclic and MainLearningEnv action masking is verified. C-08 is resolved by deriving all 25 curriculum difficulty values directly from the unchanged per-skill calibration CSV. Full-suite and affected experiment evidence is recorded above. Other concern IDs were not modified.




## Final implementation review update — C-02 through C-06

### C-02 — Resolved

The stale heading in src/environment/encoding.py now identifies the five-topic proposal-aligned StudentEnv tabular toy MDP. This was documentation-only; no encoding behavior changed.

### C-03 — Resolved

The regenerated Environment_Report_M1.docx now includes in-text citations tied to its bibliography: BKT and individualized tracing rationale [1, 2, 4], ASSISTments/pyBKT calibration [3, 6], and the grade-level ratio/percent progression [7]. The source section contains entries [1]–[7] in order. [7] links to the official Common Core mathematics standards. The literature supports the model family and broad curriculum connections; it is not presented as empirical validation of every project-specific graph edge.

### C-04 — Resolved

MDP_Specification_M1.pdf was rebuilt as a two-page specification. Page 1 contains the environment contract, MainLearningEnv POMDP state/action/transition/reward table, StudentEnv state/action tables, topic/prerequisite table, and a directed five-topic graph. Page 2 contains StudentEnv transition-probability and next-state rules, reward terms/defaults, and verification evidence. pdfinfo reports two pages; both pages were rendered and visually inspected. This verifies the requested elements beyond page count/layout alone.

### C-05 — Resolved; improvement verified

**Cause:** the old selection rule included all nine policies in rank alignment, but its positive-margin filter compared the tutor only with five designated exploit probes; it did not require the tutor to exceed random-valid. The old tracer prior was zero, which changed the heuristic tutor's topic/activity choices, and the time-cost weight was 0.60. random-valid was a legitimate baseline, not evidence of reward hacking.

**Action:** reran the 243-weight grid on 200 validation students per policy. Selection follows return/true-learning rank alignment and positive margin over designated exploit probes; random-valid remains an ordinary policy. Validation selected alpha=20, beta=2, lambda=0.15, delta=0.25, eta=1. Rank alignment rose from 0.600 to 0.817 and designated-exploit margin from 0.0645 to 0.4095. A validation-only 2x2 ablation isolated the joint change: at prior=0/lambda=0.60 tutor vs random return/gain was 0.413/0.455 and 1.055/1.123; at prior=0.55/lambda=0.15 it was 8.812/6.365 and 1.339/1.238. No test result participated in selection.

**Independent test:** 200 paired test seeds gave tutor return 24.818 and random-valid 19.232. Tutor-minus-random return was 5.587 +/- 2.361 (95% CI half-width); tutor-minus-random hidden mastery gain was 0.125 +/- 0.099. The corresponding paired random-minus-tutor values are in results/m1/validation_summary.json. This comparison supports the specific fixed tutor and environment; it is not a claim about learned Double DQN/MaskablePPO agents.

### C-06 — Resolved; correlation limitation remains

**Confirmed mismatch:** KnowledgeTracer populated per-topic forget_k and prior_k arrays but its forgetting transition used scalar population aliases. src/environment/student_model.py now uses each topic's calibrated rate and prior; a regression test asserts the exact per-topic forgetting update. The tracer also began with a zero continuous-mastery belief, while the simulator initializes students above zero. Its new continuous-mastery prior is a distinct model parameter, not the ASSISTments BKT P(L0).

**Validation-only selection:** experiments/calibrate_tracer_prior.py compared eight declared priors on 200 validation students using the original tutor-based E9 protocol. It selected 0.55 by minimum endpoint MAE. On 200 independent test seeds under primary E9, legacy zero prior yielded MAE 0.4503 and r=0.7055; selected prior yielded MAE 0.1047 and r=0.6971. The controlled fixed-action test diagnostic yielded MAE 0.5514 to 0.1447, with r=0.0434 to 0.0815.

**Limit:** MAE improved strongly; primary-policy correlation did not improve and remains below the earlier 0.90 target. The fixed-action diagnostic also shows weak correlation, consistent with sparse per-topic responses in the 60-step horizon and unobserved individual ability/learning/response differences. The metric target and test set were not changed, test data was not used to tune, and no further tuning was attempted. The actual limits are reported rather than claiming the correlation target was met.

### Verification summary

Historical entries above preserve the evidence available when each concern was first reviewed. Where those numbers differ from the final C-02 through C-06 update below, the final update is authoritative; the older C-05/C-06 values are explicitly marked as superseded baselines. The C-07/C-08 verification block records the earlier closure run and is historical for test counts and reward results.

- Full suite after the Step 3.1 calibration-review corrections: 76 passed in 24.05 seconds from member_1_environment_FINAL (smoke.log).
- Full E1–E9 rerun: 200 test students; E7 sampled 50,000 transitions; E5–E6 paired differences and E9 prior arms are in current result files.
- get_model()/step() consistency remains covered by the existing model-export tests; C-06 changes only the MainLearningEnv tracer.
- Project dimensions remain StudentEnv 5 topics/243 states/15 actions and MainLearningEnv 20 topics/80 actions/63 compact features.
- C-01, C-07, and C-08 retain their previously documented resolved status; no edits were made to their implementation scope.

### C-09 — StudentEnv prerequisite dynamics lacked a direct regression test

- **Category:** Verification gap (not a confirmed runtime defect)
- **Importance:** Low
- **Status:** Resolved by targeted test
- **Evidence:** The graph tests asserted the five-edge compressed chain and acyclicity (`tests/test_encoding.py:82–93`), while the action-mask tests covered MainLearningEnv (`tests/test_action_mask.py:8–52`). A search of the test suite found no direct assertion that an unmet StudentEnv prerequisite scales learning probability and adds the configured reward penalty. Runtime implementation was already present in `src/environment/discrete_env.py:175–185` and `220–247`.
- **Why it was a concern:** The graph can be structurally valid while its tabular transition and reward effects regress unnoticed.
- **Resolution:** Added `test_studentenv_prerequisite_scales_learning_and_penalizes_violation` at `tests/test_transitions.py:9–37`. It verifies the configured learning-probability multiplier and the per-outcome prerequisite penalty. The targeted test passed; the full suite passed **74 tests** in 27.63 seconds (`smoke.log`). No environment behavior or graph edge changed.
- **Timing:** Resolved during Step 2.2 runtime-integration review.

### C-10 — Calibration documentation described the wrong curriculum and transfer rule

- **Category:** Documentation/scientific-provenance mismatch
- **Importance:** Medium
- **Status:** Resolved
- **Evidence:** The module docstring in `calibration/calibrate_assistments.py:38–44` previously described the project curriculum as introductory programming and said skill identities were never transferred. The actual 20-topic and five-topic curricula are mathematics topics; `src/environment/curriculum.py` matches their exact names to the per-skill calibration rows, and missing rows fail curriculum construction.
- **Why it was a concern:** It misstated both the project's domain and how per-skill estimates enter the simulator, which could make the calibration sound like cross-domain population-only transfer.
- **Resolution:** The docstring now says the curricula are mathematics curricula and distinguishes exact-name per-skill parameters from population summaries. It also states that historical 2009–2010 parameters do not establish generalization to current learners or other courses. Runtime behavior and fitted parameters were not changed.
- **Timing:** Resolved during Step 3.1 source/provenance review.

### C-11 — Deduplication could silently discard a repeated BKT key with a conflicting label

- **Category:** Data-cleaning validation concern
- **Importance:** Medium
- **Status:** Resolved for the current dataset and guarded for future inputs
- **Evidence:** `calibration/calibrate_assistments.py:100–111` deduplicates on `(user_id, order_id, skill_name)`. The current local `calibration/data/as.csv` has 525,534 rows; the tested repeated BKT keys had no conflicting `correct` labels. With the calibration's 50-student/30-skill selection, cleaning reproduces the saved counts exactly: 525,534 raw rows; 421,318 after missing/binary/original filters; 300,389 after deduplication; 201,411 final rows across 3,917 students and 30 skills. The source file SHA-256 was unchanged during this review.
- **Why it was a concern:** The earlier comment called these “exact duplicates,” but the implementation deduplicates by a subset of columns. A future copy with conflicting correctness labels could silently retain one outcome and alter fitted BKT sequences.
- **Resolution:** The pipeline now checks correctness-label agreement within each repeated key and raises a clear `ValueError` on conflict before dropping duplicate BKT observations. Added `tests/test_calibration.py` cases cover identical-label deduplication and conflicting-label rejection. Focused tests: **2 passed**; full suite: **76 passed in 24.05 seconds**. Current cleaned rows match the previously saved calibration summary, so no calibration parameter table or downstream experiment was replaced.
- **Recalibration note:** One attempt to refit pyBKT did not emit results and was stopped after no Python process or output was observable. The existing fit remains the Dec. 4 saved fit; this review verified that its model-relevant cleaned rows are unchanged and that the existing parameter-file SHA-256 remained the same. No claim is made that a new fit was produced.
- **Timing:** Resolved during Step 3.1 dataset-cleaning review; the persisted pyBKT fit remains the existing verified artifact.


### C-12 — Saved calibration artifact omits the skill-cap rationale and a fit argument

- **Category:** Calibration provenance / reproducibility
- **Importance:** Medium
- **Status:** Needs Verification
- **Evidence:** data/m1/calibration/calibration_summary.json records skills: 30, while min_students, max_skills, and num_fits are not stored. calibration/calibrate_assistments.py:245–246 defaults to min_students=50, max_skills=40, and num_fits=5; the CLI uses max-skills 40 at line 321. Replaying the cleaned data with a 50-student threshold and K=30 reproduced the saved cleaning counts (see C-11), indicating this artifact used a cap of 30, but not why 30 was chosen or the exact fit-count override.
- **Why it is a concern:** A reviewer can reproduce the selection rule from the code and counts, but cannot prove the historical rationale for selecting 30 skills or every pyBKT fit option from the saved artifact/log.
- **Resolution attempted:** Documented the observed/reconstructed selection rule and explicitly marked the historical rationale and exact num_fits as unknown in README, assumptions, and this tracker. No parameters or results were regenerated, and no post-hoc rationale is presented as historical fact.
- **Suggested next step:** If exact reproducibility is required, rerun calibration with explicit CLI arguments and preserve those arguments in a new calibration artifact; do so only after deciding whether to replace the current saved fit.
- **Timing:** Recorded during Step 3.1 remaining calibration review.

### C-13 — Documentation overstated per-topic parameter use in MainLearningEnv

- **Category:** Documentation / implementation mapping mismatch
- **Importance:** Medium
- **Status:** Resolved by correcting the mapping description
- **Evidence:** src/environment/gymnasium_env.py:124–130 constructs StudentSimulator from profile parameters and separately passes per-skill rows to KnowledgeTracer. src/environment/profiles.py:48–72 builds simulator values from population medians with profile multipliers. src/environment/student_model.py:176–183, 221–247 uses the simulator's scalar/profile rates; :304–323, 363–411 maps per-topic arrays into the tracer. src/environment/discrete_env.py:92–100, 183–204 uses only per-topic learn/forget in StudentEnv transitions. Prior documentation and two KnowledgeTracer comments described the MainLearningEnv parameters imprecisely: the hidden simulator uses population-profile rates, while the tracer uses per-topic calibrated rates. The code comment at student_model.py:385 said population despite reading learn_k[topic].
- **Why it is a concern:** It could lead readers to think the hidden simulator's student transition and answer generation vary by topic according to the per-skill fit. In fact those simulator parameters are profile-level population medians; per-topic variation enters the KnowledgeTracer.
- **Resolution:** Corrected the calibration module docstring, README, assumptions file, generated Word/PDF report wording, and KnowledgeTracer class/inline comments. Runtime model and fitted data were not changed. Existing targeted regression checks cover per-topic tracer forgetting, per-topic curriculum difficulty derivation, and StudentEnv calibrated transition rates; rerun after the documentation build.
- **Timing:** Resolved during Step 3.1 remaining calibration review.


### C-14 — StudentEnv profile learning values were described as direct probabilities

- **Category:** Documentation / parameter semantics
- **Importance:** Medium
- **Status:** Resolved
- **Evidence:** src/environment/profiles.py:97–104 lists tabular profile reference values 0.70/0.50/0.35, while src/environment/discrete_env.py:98–100 and 183–204 divides them by the Average references and applies the ratios to each skill's calibrated learns/forgets. For Addition Whole Numbers, the actual average-profile skill learning rate is 0.2714, not 0.50.
- **Why it is a concern:** Readers could mistake README profile values for the actual per-step probability of a level increase and misinterpret experiment results.
- **Resolution:** Corrected the code comment, README, and assumptions note to label these as profile references and document the exact per-skill scaling equations. No transition behavior changed.
- **Timing:** Resolved during Step 4 profile review.

### C-15 — Profile tests contained a stale four-topic vector and dead conditional

- **Category:** Test coverage / stale test code
- **Importance:** Low
- **Status:** Resolved
- **Evidence:** tests/test_profiles.py previously created an unused state from four mastery levels and passed four-topic vectors to the five-topic StudentEnv. Its mean-gain assertion also contained an unreachable if-False branch.
- **Why it is a concern:** The profile test did not verify the state vector against the current environment dimension and carried misleading old dimensions.
- **Resolution:** The test now builds the initial level vector from fast.n_topics, asserts a five-topic encode/decode round-trip, compares profile learning probabilities on that valid vector, and removes the dead conditional.
- **Timing:** Resolved during Step 4 profile review.

### C-16 — MainLearningEnv initial-mastery scaling saturates at the 0.60 cap

- **Category:** Design limitation / parameter-effectiveness
- **Importance:** Medium
- **Status:** Needs Verification
- **Evidence:** src/environment/profiles.py:61–65 computes min(0.60, population prior × prior_mult). The saved population prior is 0.7206, so Average/Fast/Forgetful/Careless all resolve to 0.60; Slow resolves to 0.4324. Fast's prior_mult=1.5 has no effective influence under this calibration.
- **Why it is a concern:** The profile specifications include different prior multipliers, but most are masked by the cap. The cap may be intentional to keep cold-start mastery below the 0.85 mastery threshold, but that rationale is not documented in the Proposal or source.
- **Action:** Documented the effective values and retained the current cap because changing it would alter every MainLearningEnv profile's initial state and require rerunning the affected experiments. Confirm whether the 0.60 cold-start ceiling is the intended design before changing it.
- **Timing:** Recorded during Step 4 profile review.

### C-17 — E1 profile figure title was clipped

- **Category:** Figure layout
- **Importance:** Low
- **Status:** Resolved
- **Evidence:** figures/fig_learning_curves.png clipped the right end of its long title at the image boundary.
- **Why it is a concern:** The figure looked unfinished when used for profile comparison.
- **Resolution:** Shortened the title in experiments/validate_environment.py and regenerated only E1 with the same 200 test seeds per profile. The experiment values were verified unchanged; only the plot title/layout was intended to change.
- **Timing:** Resolved during Step 4 profile review.

### C-18 — README full-suite result was stale

- **Category:** Documentation / verification record mismatch
- **Importance:** Low
- **Status:** Resolved
- **Evidence:** README.md previously reported 70 passed in 26.77 seconds, while the later `smoke.log` records 76 passed in 24.05 seconds after the Step 3.1 calibration-review corrections. The Step 4 targeted profile run separately records 5 passed in 0.55 seconds.
- **Why it is a concern:** Readers could mistake an older suite result for the latest full-suite verification and confuse it with the focused Step 4 run.
- **Resolution:** Updated the README to name the authoritative full-suite log result and separately record the current Step 4 focused result. No code or experiment behavior changed.
- **Timing:** Resolved during Step 4 final verification.


## Steps 5–13 release review

- **C-06:** Implementation correction remains resolved. Independent E9 test MAE = 0.104735 and r = 0.697104 with the selected prior. The earlier 0.90 correlation target remains unmet. The independent test set and evaluation protocol were retained.
- **C-12:** Future-run provenance gap fixed. calibration/calibrate_assistments.py now emits fit_settings with the skill filters and requested and used pyBKT fit counts. Existing artifacts do not establish the exact historical fit count or why the cap was 30. Historical provenance remains Needs Verification. The metadata regression test verifies the saved settings.
- **C-16:** Verified saturation remains a design limitation. Four named profiles resolve to baseline 0.60 and Slow resolves to about 0.4324 before randomization. The cap rationale remains Needs Verification. The Proposal requests profile variation and does not prescribe distinct initial mastery for every profile.

### C-19 — Tabular state encoding accepted malformed mastery vectors

Confirmed input validation bug, medium, Resolved. src/environment/discrete_env.py::encode_state accepted lengths other than five and silently truncated fractional levels. The environment now checks length and uses the shared level encoder, which rejects non-integral levels. Valid states retain their existing IDs. Regression test: tests/test_encoding.py::test_tabular_state_encoder_rejects_wrong_length_and_fractional_levels.

### C-20 — Invalid action IDs could bypass validation

Confirmed input validation bug, medium, Resolved. The encoders in src/environment/encoding.py and src/environment/discrete_env.py now share the existing ID validator. Booleans wrapped by NumPy and non-finite inputs are rejected. Transition cache lookups validate before computing the key, preventing fractional IDs from aliasing valid cached IDs. Verified in tests/test_encoding.py and exact-model tests.

### C-21 — Team examples and Blackboard serialization disagreed with the actual interface

Confirmed integration bug, high, Resolved. usage_example.py and team_integration_example.py now use the real Blackboard call and nested fields. Console messages run under Windows cp1252. INTERFACE_CONTRACT.md documents the actual config and info keys. src/environment/gymnasium_env.py::blackboard emits native integer IDs so JSON serialization succeeds. Signatures and message fields are unchanged. Both examples ran successfully and the Blackboard contract test verifies JSON round-tripping.

### C-22 — Release verification records were stale

Documentation, low, Resolved. TRACEABILITY_MATRIX.md points at the actual tracer regression/experiment evidence. README.md, smoke.log and results/test_suite_latest.txt record the new full-suite run from the final path (79 passed in 25.74 seconds).

The input validation and JSON fixes do not alter dynamics or reward on valid trajectories. Calibration provenance is written for future fits. No study experiment was rerun. Existing results, figures, Notebook, Word and PDF were checked against the previous manifest and retain their hashes.

## Final independent audit

The submitted Proposal pages 2–3 and Task Distribution pages 1–3, 7 and 9 were reread. An independently enumerated Bernoulli kernel checked all 10,935 P/R rows across the three tabular profiles, and a seeded step checked the transition support and reward in all 10,890 nonterminal profile/state/action combinations. Both Gymnasium observation variants passed 120 seeded paired steps in total, checking masks, observations, clock, Blackboard JSON and rewards. A direct IRT calculation and belief normalization checks passed. Thirty default-mode episodes were identical to the pre-audit code step by step, including the prerequisite skipper probe. The full suite passed 82 tests in 24.55 seconds.

- **C-06:** E9 test MAE 0.104735 and r 0.697104 reproduced by inspection of the saved evidence and evaluation code. Selection used validation seeds. The earlier 0.90 target remains unmet. Implementation correction remains closed; this is a measured performance limitation.
- **C-12:** The archived Claude JSONL, record at line 723, gives --num-fits 2 --max-skills 30 for the real data run producing calib_real.log. All eight top-level entries in that log, including held-out evaluation, match the population artifact exactly. Fit argument recovered. Only the reason for choosing the cap remains undocumented.
- **C-16:** The cap still binds for four profile means with the saved prior (Slow resolves to 0.4324). The Proposal does not specify distinct starting values for every profile. The original cap rationale remains undocumented.

### C-23 — Sampled assessment could pay false mastery bonuses

Confirmed runtime reward bug, medium, Resolved. Seed 0 with sampled assessment and learning disabled paid two mastery bonuses at true mastery 0.60. src/environment/gymnasium_env.py now confirms mastery against the expected hidden score, preserving the sampled mastery-gain term. Zero sampled items are rejected. Tests cover false positives, a genuine crossing, and one-time payment. Sampled-score clipping bias is documented.

### C-24 — No-forgetting ablation left tracer decay enabled

Confirmed ablation bug, medium, Resolved. src/environment/gymnasium_env.py now disables tracer forgetting when the simulator switch is off. The targeted regression preserves the belief of an idle, previously practised topic. The retention clock remains available to consumers.

### C-25 — Release reports misstated reward, profile and calibration details

Documentation, medium, Resolved. The Word and PDF now show duration as minutes/10, the corrected pyBKT citation and the expected-score mastery threshold. The Word table labels the tabular rates as references. The PDF root description matches the all-Low start. README, interface notes and the executed notebook were synchronized. All five Word pages and two PDF pages were rendered and reviewed. Stored experiment outputs and plots were retained after default-mode equivalence checks; the affected optional modes are covered by focused regressions.

Team integration is ready for Member 1's contract. The downstream agent implementations and real-student validity are distinct from this audit. The optional SB3 and sb3-contrib packages were not installed locally; the public Gymnasium, integer action and mask contracts were exercised directly.
