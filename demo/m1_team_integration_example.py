"""Show how tabular agents and main-environment agents consume the APIs.

StudentEnv supports tabular Q-learning, Monte Carlo, and exact-model DP.
MainLearningEnv supports the proposal's Double DQN and MaskablePPO interfaces.
"""
import numpy as np

# ── Tabular Dynamic Programming, Monte Carlo, and Q-learning ─────────────────
from src.environment import StudentEnv

def demo_tabular_agent():
    env = StudentEnv("average")          # or "fast", "slow_forgetful"
    P, R = env.get_model()               # shape (243, 15, 243)

    # Exact Value Iteration from the exported model.
    gamma = env.gamma
    V = np.zeros(env.n_states)
    for _ in range(500):
        Q = np.einsum("ijk,ijk->ij", P, R) + gamma * (P @ V)
        V = Q.max(1)
    pi_vi = Q.argmax(1)
    print(f"VI optimal value at s=0: {V[env.initial_state]:.3f}")
    print(f"  Policy actions (first 10 non-terminal): {pi_vi[:10].tolist()}")

    # Train a tabular Q-learning sanity-check policy using step().
    q = np.zeros((env.n_states, env.n_actions))
    rng = np.random.default_rng(0)
    n_episodes = 500
    for episode in range(n_episodes):
        state = env.reset(seed=episode)
        epsilon = max(0.05, 1.0 - episode / (n_episodes * 0.8))
        for _ in range(env.horizon):
            if rng.random() < epsilon:
                action = int(rng.integers(env.n_actions))
            else:
                action = int(np.argmax(q[state]))
            next_state, reward, done, _ = env.step(action)
            target = reward if done else reward + gamma * np.max(q[next_state])
            q[state, action] += 0.15 * (target - q[state, action])
            state = next_state
            if done:
                break
    print(f"Q-learning table shape: {q.shape}; episodes: {n_episodes}")

    # Demonstrate one episode with the model-based VI policy.
    state = env.reset(seed=0)
    total_r = 0.0
    for _ in range(env.horizon):
        a = int(pi_vi[state])
        state, r, done, info = env.step(a)
        total_r += r
        if done:
            break
    print(f"  VI policy episode return: {total_r:.2f}")

demo_tabular_agent()

# ── MainLearningEnv: Gymnasium API for deep RL ────────────────────────────────
from src.environment import MainLearningEnv

def demo_deep_agent():
    env = MainLearningEnv(profile="average")
    obs, info = env.reset(seed=42)
    print(f"\n[MainLearningEnv] obs shape={obs.shape}  action_space={env.action_space}")

    mask = env.action_masks()           # pass to MaskablePPO via sb3-contrib
    valid = np.where(mask)[0]
    print(f"  valid actions: {valid.tolist()}")

    for step in range(5):
        a = int(np.random.default_rng(step).choice(np.where(env.action_masks())[0]))
        obs, reward, terminated, truncated, info = env.step(a)
        print(f"  step {step+1}: act={a} reward={reward:+.4f}")
        if terminated or truncated:
            break

demo_deep_agent()

# ── Evaluation and XAI helper ────────────────────────────────────────────────
from src.environment.interface import BlackboardSnapshot

def eval_episode(policy_fn, profile="average", seed=0, n_steps=200):
    """Run one episode and return the BlackboardSnapshot at the end."""
    env = MainLearningEnv(profile=profile)
    obs, info = env.reset(seed=seed)
    reward = 0.0
    for _ in range(n_steps):
        a = policy_fn(obs, env.action_masks())
        obs, reward, terminated, truncated, info = env.step(int(a))
        if terminated or truncated:
            break
    return env.blackboard(info, reward)

snap: BlackboardSnapshot = eval_episode(
    lambda obs, mask: np.random.default_rng().choice(np.where(mask)[0])
)
print(f"\nFinal blackboard snapshot - step={snap.step}")
print(f"  Estimated mastery (all topics): {np.round(snap.assessment.estimated_mastery, 3)}")
print(f"  Unlocked topics: {snap.curriculum.candidate_topics}")
print(f"  Alerts: {snap.progress.alerts}")
