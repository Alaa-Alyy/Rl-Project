# Requirements Traceability Matrix — Member 1

| Requirement (from Phase 1 spec) | Implementation | File | Test |
|--------------------------------|---------------|------|------|
| Five-topic tabular toy for Q-learning | `StudentEnv` (243 states, 15 actions, base-3 encoding) | `src/environment/tabular_env.py`, `src/environment/curriculum.py` | `test_encoding.py`, `test_model_export.py` |
| Gymnasium-compatible environment | `MainLearningEnv` (registered as "AdaptiveLearningPath-v0") | `src/environment/gymnasium_env.py` | `test_environment.py` |
| Action masking for valid actions | `action_masks()` method; prerequisite threshold | `src/environment/gymnasium_env.py` | `test_action_mask.py` |
| Student knowledge model (BKT-style) | `StudentSimulator` with IRT response + BKT-style learning | `src/environment/student_model.py` | `test_transitions.py` |
| Bayesian Knowledge Tracing | `KnowledgeTracer` (grid filter, 21 × 13 bins) | `src/environment/student_model.py` | `tests/test_environment.py::test_mastery_updates_and_estimate_tracks_truth`; `results/m1/validation_summary.json` (E9) |
| Prerequisite curriculum / DAG | `Curriculum`, `Topic`, topological validation | `src/environment/curriculum.py` | `test_encoding.py::test_dags_are_acyclic` |
| Reward function with decomposition | `RewardComponents`, `weighted_components`, anti-hacking | `src/environment/reward.py` | `test_reward.py` |
| Exact P/R export for DP and MC agents | `get_model()` → (243,15,243) tensors | `src/environment/discrete_env.py` | `test_model_export.py`, `test_transitions.py` |
| Law-of-large-numbers consistency check | `test_lln_step_matches_P` (40,000 samples, 5σ) | `tests/test_transitions.py` | ✓ passes |
| Student profiles (fast/average/slow) | `TABULAR_PROFILES`, `MAIN_PROFILE_SPECS` | `src/environment/profiles.py` | `test_profiles.py` |
| pyBKT calibration on ASSISTments | `calibrate_assistments.py` with pyBKT EM | `calibration/calibrate_assistments.py` | `--synthetic-check` flag |
| Reward tuning experiments | Grid search (243 configs), Spearman alignment | `experiments/reward_tuning.py` | `results/reward_tuning_summary.json` |
| Hacking probe policies | 8 comparison policies (ordinary baselines and designated exploit probes) | `experiments/probe_policies.py` | `validate_environment.py::E5-E6` |
| Validation experiments (E1–E9) | Full validation suite with 95% CIs | `experiments/validate_environment.py` | (run separately) |
| Team interface contract | `TabularEnvProtocol`, `BlackboardSnapshot` | `src/environment/interface.py` | `test_contract_interface` |
| POMDP hidden state | `info["hidden"]` only; agent sees `p̂` not `m` | `src/environment/gymnasium_env.py` | `test_environment.py` |
| Forgetting mechanism | Hazard F(1−exp(−Δt/stability)) | `src/environment/student_model.py` | `test_forgetting_reduces_mastery_over_time` |
| Seeds for reproducibility | Calibration=42, train/val/test splits | `src/environment/config.py` | `test_tabular_seed_reproducible` |
| IRT item response model | P = G + (1−S−G)·σ(1.7(θ+4(m−0.5)−b)) | `src/environment/student_model.py` | `test_transitions.py` |
| Tabular optimal policy non-trivial | `test_optimal_policy_not_always_medium` | `tests/test_model_export.py` | ✓ passes |
| Completion terminal state | state 242 absorbing, +20 completion reward | `src/environment/tabular_env.py` | `test_model_export.py::test_terminal_absorbing` |
| Fifth topic is dataset-backed | `Proportion` has calibrated per-skill BKT parameters and follows Finding Percents | `src/environment/curriculum.py`, `data/m1/calibration/per_skill_bkt_params.csv` | `test_encoding.py`, `test_transitions.py` |
| Toy prerequisite chain is explicitly documented as a compressed sanity-check curriculum; main graph retains full dependencies | Separate graph definitions and DAG/action-mask checks | `src/environment/curriculum.py`, `src/environment/gymnasium_env.py` | `test_encoding.py::test_tabular_curriculum_is_intentionally_compressed_chain`, `test_action_mask.py` |
| IRT topic difficulty follows calibrated BKT prior exactly for both curricula | `b=(0.5-prior)*3`; missing or invalid calibration is rejected | `src/environment/curriculum.py`, `data/m1/calibration/per_skill_bkt_params.csv` | `test_encoding.py::test_every_curriculum_irt_difficulty_matches_calibrated_prior` |
| Reward selected with validation-only tuning and compared to random-valid on independent test seeds | 243 candidates, 200 validation students/policy; 2x2 prior/time-cost validation ablation; paired 200-seed test comparison; random-valid is not labeled hacking | experiments/reward_tuning.py, experiments/validate_environment.py, results/reward_tuning_summary.json, results/reward_policy_ablation_summary.csv, results/m1/validation_summary.json, figures/fig_reward_policy_ablation.png | Full E1-E9 rerun; paired return and true-gain intervals exported |
| Knowledge Tracer initial prior selected only on validation data | Eight-candidate MAE grid; independent test report; per-topic forgetting uses calibrated forget_k[k]/prior_k[k] | experiments/calibrate_tracer_prior.py, src/environment/student_model.py, src/environment/config.py | tests/test_environment.py::test_tracer_initial_mastery_prior_is_validation_calibrated_default, ::test_knowledge_tracer_forgetting_uses_per_topic_parameters |
| MDP specification includes required state/action/transition/reward tables and a prerequisite diagram | Two-page generated PDF, visually inspected; StudentEnv dimensions and exact transition/model contract stated | experiments/refresh_reports.py, MDP_Specification_M1.pdf | pdfinfo reports 2 pages; both rendered pages inspected |
| Scientific educational rationale is linked to real bibliography entries | In-text [1,2,4] BKT citations and [7] official math standards; citations map to references [1]-[7] | experiments/refresh_reports.py, Environment_Report_M1.docx | Extracted text confirms citations occur in prose and reference list |
