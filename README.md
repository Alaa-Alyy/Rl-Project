# Rl-Project
project

## Member 1: Adaptive Learning Environment

- Run from the repository root: `python -m pip install -r requirements.txt`.
- Environment API: `from src.environment import MainLearningEnv, StudentEnv`.
- Run the smoke demos with `python -m demo.m1_usage_example` and
  `python -m demo.m1_team_integration_example`.
- Run M1 tests with `python -m pytest tests/m1 -q`.
- See [interface contract](docs/m1/INTERFACE_CONTRACT.md),
  [MDP specification](reports/MDP_Specification_M1.pdf), and
  [environment report](reports/Environment_Report_M1.docx).
- The fitted parameters in `data/m1/calibration/` are sufficient to run
  the environment. For refitting, obtain the source ASSISTments dataset
  per the provider's terms and pass it with
  `python -m src.environment.calibration.calibrate_assistments --data PATH`.
- Saved experiment results and figures are under `results/m1/`.
