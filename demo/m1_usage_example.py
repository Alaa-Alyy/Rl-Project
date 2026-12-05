"""
usage_example.py
Quick demonstration of both environments for Member 1 deliverable.
Run:  python usage_example.py
"""
import numpy as np
from src.environment import StudentEnv, MainLearningEnv

# ── 1. Tabular StudentEnv (used by Members 2-6 for DP/Q-learning) ─────────────
env = StudentEnv("average")
print(f"=== StudentEnv (Tabular, {env.n_states} states x {env.n_actions} actions) ===")
P, R = env.get_model()
print(f"P shape: {P.shape}, sums to 1: {np.allclose(P.sum(2), 1)}")

state = env.reset(seed=42)
print(f"Initial state: {state}  levels: {env.decode_state(state)}")
for step in range(5):
    action = np.random.default_rng(step).integers(env.n_actions)
    s2, r, done, info = env.step(int(action))
    topic, diff = env.decode_action(int(action))
    print(f"  step {step+1}: act=({topic},{diff}) -> s={s2} r={r:+.1f} done={done}")
    if done:
        break

# ── 2. MainLearningEnv (Gymnasium, 20 topics, used for DQN/PPO) ───────────────
print("\n=== MainLearningEnv (Gymnasium, 20 topics x 4 activities) ===")
main_env = MainLearningEnv(profile="fast")
obs, info = main_env.reset(seed=0)
print(f"Obs shape: {obs.shape}  Action space: {main_env.action_space}")
mask = main_env.action_masks()
print(f"Valid actions (first 10): {np.where(mask)[0][:10].tolist()}")

for step in range(3):
    valid = np.where(mask)[0]
    action = int(np.random.default_rng(step).choice(valid))
    obs, reward, terminated, truncated, info = main_env.step(action)
    mask = main_env.action_masks()
    print(f"  step {step+1}: act={action} -> reward={reward:+.3f} truncated={truncated}")

# ── 3. Blackboard snapshot (team integration) ─────────────────────────────────
print("\n=== Blackboard snapshot ===")
snap = main_env.blackboard(info, reward)
print(f"Step: {snap.step}")
print(f"Estimated mastery (first 5 topics): {np.round(snap.assessment.estimated_mastery[:5], 3)}")
print(f"Unlocked topics: {snap.curriculum.candidate_topics}")
