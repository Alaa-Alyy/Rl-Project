# Member 3 result scripts and files

Everything here is run from the project root (the folder that contains `src/` and `experiments/`).

## 1. Setup

    pip install torch numpy matplotlib pytest

Tests:

    python -m pytest tests/m3

Expected: 6 tests pass (confirmed).

## 2. Training

Main run (mixed population, one seed):

    python -m experiments.train_dqn --steps 200000 --lr 0.0001 --batch 256 --demo-episodes 300 --eps-start 0.3 --eps-fraction 0.5 --seed 0

Per-profile run:

    python -m experiments.train_dqn --steps 200000 --lr 0.0001 --batch 256 --demo-episodes 300 --eps-start 0.3 --eps-fraction 0.5 --profile fast

Profiles: `fast`, `slow`, `forgetful`, `careless`.

Network size option:

    python -m experiments.train_dqn ... --hidden 128 128

Each run writes:
- `results/m3/logs/dqn_train_<tag>.csv` (one row per episode)
- `results/m3/checkpoints/dqn_<tag>.pt` (trained model)
- `results/m3/eval_<tag>.json` (evaluation on 200 test students)

Each run also prints a results table to the terminal.

## 3. Result scripts

Run these after training. Each one reads files from `results/m3/`.

    python -m experiments.aggregate_seeds
    python -m experiments.plot_curves
    python -m experiments.export_q_logs

| Script | Reads | Writes |
|---|---|---|
| `aggregate_seeds` | `eval_*.json` | `summary_seeds.csv`, `summary_seeds.md` |
| `plot_curves` | `logs/dqn_train_*.csv` | `plots/curves_<profile>_<config>.png` |
| `export_q_logs` | `checkpoints/*.pt` | `q_logs/*.csv` and `q_logs/*.npz` |

Options:
- `aggregate_seeds --dir <folder>` summarises a different folder (for example the network sweep).
- `plot_curves --window 100` changes the smoothing window (default 100 episodes).
- `export_q_logs --episodes 20 --split test` controls how many students are exported.

## 4. Folder layout

    results/m3/
      checkpoints/          trained models (.pt)
      logs/                 per-episode training CSVs
      plots/                training curve PNGs
      q_logs/               per-step Q-value logs (CSV + NPZ)
      eval_*.json           evaluation results per run
      summary_seeds.csv/.md summary tables (mixed population, 5 seeds)
      sweep_net/            128x128 network runs
      sweep_buffer/         buffer 50k run
      sweep_target/         hard target update run
      sweep_eps/            epsilon fraction 0.2 run

## 5. Q-log format (for Member 6)

Each checkpoint gives one CSV and one NPZ. Row i in the CSV matches entry i in the NPZ arrays.

CSV columns:
- `episode`, `student_seed`, `step`: which student and step.
- `action`: the chosen action id (0-79).
- `q_total`: total Q of the chosen action.
- `second_action`, `q_gap`: runner-up action and the Q difference to it.
- `n_valid`: number of valid (unmasked) actions at that step.
- `q_mastery_gain`, `q_challenge_fit`, `q_time_cost`: Q per head for the chosen action.
- `r_mastery_gain`, `r_challenge_fit`, `r_time_cost`: one-step reward per head.
- `reward`: total one-step reward.

NPZ arrays:
- `obs` (N, 63): state vectors.
- `mask` (N, 80): valid-action masks.
- `q_heads` (N, 3, 80): Q per head per action.
- `head_names`: names of the three heads.
- `reward_scale`: 0.1.

Notes for Member 6:
- Q values are in training units. Divide by `reward_scale` (0.1) to get reward units.
- Q values are discounted future returns. The `r_*` columns are one-step rewards.
- `q_heads` includes masked actions. Apply `mask` before ranking actions.
- Map action ids to topic and activity using the environment's action definition (Member 1).

Verified: the three head values add up to `q_total`, and the three reward parts add up to `reward` in the rows checked.

## 6. Known issues

- `export_q_logs` assumes `student_seeds("test")` exists in the environment code. If it fails, check the split name with Member 1.
- Training plots show mastery gain as a per-episode sum. Tables show normalised learning gain. These are different metrics.
- Profile results and tuning checks use one seed. Do not present them as multi-seed results.

## 7. Where the results are reported

- Main table and CI: `results/m3/summary_seeds.md`
- All hyperparameters, tuning checks and network check: `docs/m3/hyperparameters.md`
- Training curves: `results/m3/plots/`
- Q-logs for Member 6: `results/m3/q_logs/`