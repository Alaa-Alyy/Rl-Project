"""Build and execute the educational notebook from the current package API."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/Environment_Notebook_M1.ipynb"


def md(source):
    return nbformat.v4.new_markdown_cell(source)


def code(source):
    return nbformat.v4.new_code_cell(source)


def build():
    cells = [
        md("""# Member 1 — Adaptive Learning Path Environment

**Phase One | Idea #19**  
This notebook imports the implementation in `env/`; it does not recreate or overwrite package files. Run top to bottom from the project root.

The proposal specifies two different environments. `StudentEnv` is the small, fully enumerable five-topic MDP for tabular Q-learning and exact DP/MC integration. `MainLearningEnv` keeps the full 20-topic, 80-action setup for Double DQN and MaskablePPO."""),
        md("## 1. Load the implementation"),
        code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.environment import StudentEnv, MainLearningEnv, TABULAR_CURRICULUM, MAIN_CURRICULUM

ROOT = Path.cwd()
print('Project:', ROOT)
print('StudentEnv topics/actions:', StudentEnv().n_topics, StudentEnv().n_actions)
print('Main curriculum topics/actions:', MAIN_CURRICULUM.n_topics, MAIN_CURRICULUM.n_topics * 4)"""),
        md("""## 2. Why does StudentEnv have five topics?

The proposal calls for a five-topic toy MDP so that a tabular algorithm can be checked on a finite state space. Each topic has three mastery levels: **Low (0)**, **Medium (1)**, and **High (2)**. A fifth topic raises the state count from \(3^4=81\) to \(3^5=243\). `Proportion` is the fifth skill because it exists in the ASSISTments calibration data and naturally follows `Finding Percents` in the curriculum prerequisite graph."""),
        code("""for topic in TABULAR_CURRICULUM.topics:
    prereqs = [TABULAR_CURRICULUM.topics[i].name for i in topic.prerequisites]
    print(f'{topic.topic_id}: {topic.name} | difficulty={topic.difficulty:.2f} | prerequisites={prereqs}')

params_file = ROOT / 'data/m1/calibration/per_skill_bkt_params.csv'
skill_params = pd.read_csv(params_file).set_index('skill_name')
skill_params.loc[['Finding Percents', 'Proportion'], ['prior', 'learns', 'forgets']]"""),
        code("""calibrated = pd.read_csv(params_file).set_index('skill_name')
for curriculum in (TABULAR_CURRICULUM, MAIN_CURRICULUM):
    for topic in curriculum.topics:
        prior = float(calibrated.loc[topic.name, 'prior'])
        expected_b = (0.5 - prior) * 3
        assert np.isclose(topic.difficulty, expected_b, atol=1e-12, rtol=0)
print('All 25 curriculum topic difficulties match b=(0.5-prior)*3.')"""),
        md("## 3. State/action encoding and exact model"),
        code("""toy = StudentEnv(profile='average', seed=7)
assert toy.n_topics == 5
assert toy.n_states == 3 ** toy.n_topics == 243
assert toy.n_actions == toy.n_topics * 3 == 15
assert toy.terminal_state == toy.n_states - 1 == 242

example_state = toy.encode_state([0, 1, 2, 1, 0])
assert toy.decode_state(example_state) == [0, 1, 2, 1, 0]
proportion_hard = toy.encode_action(topic=4, difficulty=2)
print({'state_id': example_state, 'decoded_levels': toy.decode_state(example_state),
       'Proportion hard-action id': proportion_hard,
       'initial': toy.initial_state, 'terminal': toy.terminal_state,
       'calibration': toy.calibration_source})"""),
        code("""P, R = toy.get_model()
print('P and R shapes:', P.shape, R.shape)
assert P.shape == R.shape == (243, 15, 243)
assert np.allclose(P.sum(axis=2), 1.0)
assert np.all(R[toy.terminal_state, :, :] == 0)
print('Each state-action transition row sums to one; terminal state is absorbing.')"""),
        md("""### What are P and R?

`P[s, a, s′]` is the probability of reaching state `s′` after taking action `a` in state `s`. `R[s, a, s′]` is the conditional expected reward for that transition. `get_model()` exports the same transition dynamics that `step()` samples, so DP, Monte Carlo, and tabular Q-learning can use a consistent environment. The returned arrays now have shape **(243, 15, 243)**."""),
        md("## 4. Small tabular Q-learning sanity check"),
        code("""# This is a compact smoke demonstration, not a performance benchmark.
rng = np.random.default_rng(10)
Q = np.zeros((toy.n_states, toy.n_actions))
episodes, alpha, gamma = 300, 0.15, toy.gamma
for episode in range(episodes):
    state = toy.reset(seed=episode)
    for t in range(toy.horizon):
        epsilon = max(0.05, 0.8 * (1 - episode / episodes))
        action = int(rng.integers(toy.n_actions)) if rng.random() < epsilon else int(np.argmax(Q[state]))
        next_state, reward, done, info = toy.step(action)
        target = reward + (0 if done else gamma * Q[next_state].max())
        Q[state, action] += alpha * (target - Q[state, action])
        state = next_state
        if done:
            break
print('Q-table shape:', Q.shape, '| nonzero entries:', int(np.count_nonzero(Q)))"""),
        md("""The Q-table shape follows the environment at runtime. The check above only confirms that interactions and updates work with 243 states and 15 actions; it does not claim a trained or statistically evaluated policy."""),
        md("## 5. MainLearningEnv interface check"),
        code("""main_env = MainLearningEnv()
obs, info = main_env.reset(seed=123)
mask = main_env.action_masks()
print('topics:', MAIN_CURRICULUM.n_topics)
print('action space:', main_env.action_space)
print('observation shape:', np.asarray(obs).shape)
print('valid actions in initial state:', int(np.asarray(mask, dtype=bool).sum()))
assert MAIN_CURRICULUM.n_topics == 20
assert main_env.action_space.n == 80
assert len(mask) == 80"""),
        md("""This notebook checks the Gymnasium observation/action contract and action mask. `stable-baselines3` and `sb3-contrib` are optional team-side training dependencies; the environment can still be inspected without running those training algorithms."""),
        md("## 6. Current validation and reward-tuning evidence"),
        code("""def show_json(path):
    path = ROOT / path
    if path.exists():
        print(path.relative_to(ROOT))
        print(pd.json_normalize(json.loads(path.read_text(encoding='utf-8'))).T.to_string())
    else:
        print('Not generated yet:', path.relative_to(ROOT))

show_json('results/m1/validation_summary.json')
show_json('results/m1/reward_tuning_summary.json')"""),
        code("""ablation_path = ROOT / 'results/m1/reward_policy_ablation_summary.csv'
if ablation_path.exists():
    print(pd.read_csv(ablation_path).to_string(index=False))
else:
    print('Run python -m experiments.diagnose_reward_policies to generate the validation-only 2x2 ablation.')"""),
        md("""The displayed summaries come from the checked-in, regenerated result files. Experiment sample sizes and parameter sources are shown in those files; this notebook does not invent missing metrics. The 2x2 ablation is validation-only and separates the combined contribution of tracer prior and time-cost weight."""),
        md("""## 6a. Knowledge Tracer prior calibration (validation only)

The tracer starts with a continuous mastery prior selected from a small, declared candidate grid on the validation population. The ASSISTments BKT prior \(P(L_0)\) is not reused as a continuous mastery value: they represent different quantities in this simulator. The held-out test comparison is generated once after prior selection and never feeds back into tuning."""),
        code("""prior_summary_path = ROOT / 'results/m1/tracer_prior_validation_summary.json'
if prior_summary_path.exists():
    print(pd.read_csv(ROOT / 'results/m1/tracer_prior_validation.csv').to_string(index=False))
    print(json.loads(prior_summary_path.read_text(encoding='utf-8')))
else:
    print('Run python -m experiments.calibrate_tracer_prior to generate validation-only calibration evidence.')"""),
        md("## 7. Run the package tests"),
        code("""# Run from a terminal when the complete test report is needed:
# python -m pytest -q
# The project test suite is executed separately during delivery verification."""),
        md("## Notes for team integration\n\n- Allocate tabular values as `(env.n_states, env.n_actions)`; these are 243 and 15 for `StudentEnv`. Its terminal state is 242.\n- Use `get_model()` when an exact transition/reward model is needed.\n- Keep the 20-topic `MainLearningEnv` for the proposal's deep RL algorithms; its 80 action IDs are topic × four activity types.\n- The optional sampled assessment contributes to mastery gain, while first-mastery bonuses use the expected hidden score. The forgetting switch disables mastery decay in both the simulator and tracer.\n- The public environment classes are `StudentEnv` and `MainLearningEnv`.")
    ]
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    })
    namespace = {"__name__": "__notebook__"}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        stream = StringIO()
        try:
            with redirect_stdout(stream):
                exec(compile(cell.source, f"{OUT.name} cell", "exec"), namespace)
            output = stream.getvalue()
            cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text=output)] if output else []
            cell.execution_count = sum(c.cell_type == "code" and c.execution_count is not None for c in nb.cells[:nb.cells.index(cell)]) + 1
        except Exception as exc:
            cell.outputs = [nbformat.v4.new_output("error", ename=type(exc).__name__, evalue=str(exc), traceback=[])]
            cell.execution_count = None
            nbformat.write(nb, OUT)
            raise
    nbformat.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    print(build())
