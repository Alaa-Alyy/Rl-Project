"""Train + evaluate the Double DQN agent (Member 3).

    python -m experiments.train_dqn --steps 150000 --seed 0
    python -m experiments.train_dqn --steps 300000 --lr 0.00025 --batch 256 --eps-fraction 0.7 --target-update 500
    python -m experiments.train_dqn --steps 150000 --profile fast        # per-profile checkpoint
"""
import argparse
import json
import os

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv
from src.evaluation import BASELINE_POLICIES, RuleBasedPolicy, evaluate_policy
from experiments.config_m3 import FINAL

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", default=None, help="fast|slow|forgetful|careless (default: mixed population)")
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--out", default="results/m3")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--eps-fraction", type=float, default=0.4)
    p.add_argument("--target-update", type=int, default=1000, help="hard-update interval (only if --tau 0)")
    p.add_argument("--tau", type=float, default=0.005, help="soft target update rate; 0 = hard updates")
    p.add_argument("--n-step", type=int, default=3)
    p.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip")
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--buffer", type=int, default=300_000)
    p.add_argument("--demo-episodes", type=int, default=0, help="warm-start from RuleBasedPolicy episodes")
    p.add_argument("--hidden", type=int, nargs="+")
    p.set_defaults(**FINAL)
    a = p.parse_args()

    tag = f"{a.profile or 'mixed'}_seed{a.seed}_lr{a.lr}_eps{a.eps_fraction}_tau{a.tau}_n{a.n_step}_demo{a.demo_episodes}_b{a.batch}"
    env_kwargs = {"profile": a.profile} if a.profile else {}
    env = MainLearningEnv(**env_kwargs)
    agent = DoubleDQNAgent(env, seed=a.seed, lr=a.lr, batch_size=a.batch,hidden=tuple(a.hidden),
                           eps_start=a.eps_start, eps_fraction=a.eps_fraction, target_update_interval=a.target_update,
                           tau=a.tau, n_step=a.n_step, grad_clip=a.clip, buffer_size=a.buffer)
    if a.demo_episodes:
        print(f"warm start: {agent.prefill(RuleBasedPolicy(), env, a.demo_episodes)} demo transitions")
    agent.learn(a.steps, log_path=f"{a.out}/logs/dqn_train_{tag}.csv")
    ckpt = f"{a.out}/checkpoints/dqn_{tag}.pt"
    agent.save(ckpt)

    summary = {"double_dqn": evaluate_policy(lambda: DQNPolicy(agent), a.eval_episodes, env_kwargs=env_kwargs)}
    for name, cls in BASELINE_POLICIES.items():
        summary[name] = evaluate_policy(cls, a.eval_episodes, env_kwargs=env_kwargs)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/eval_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved {ckpt}\n{'policy':<14}{'reward':>16}{'gain':>14}{'steps80':>14}{'viol':>10}{'frustr':>10}")
    for name, m in summary.items():
        print(f"{name:<14}{m['cumulative_reward'][0]:>10.2f}±{m['cumulative_reward'][1]:<5.2f}"
              f"{m['learning_gain'][0]:>9.3f}{m['steps_to_mastery'][0]:>14.1f}"
              f"{m['prereq_violation_rate'][0]:>10.3f}{m['frustration_rate'][0]:>10.3f}")


if __name__ == "__main__":
    main()
