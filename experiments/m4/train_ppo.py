"""Train + evaluate MaskablePPO (Member 4) on MainLearningEnv.

    python -m experiments.train_ppo --steps 200000 --seed 0
    python -m experiments.train_ppo --steps 200000 --seeds 0 1 2 3 4            # multi-seed
    python -m experiments.train_ppo --steps 50000 --seed 0 --lr 0.0005 --n-steps 512 --batch 64 --ent-coef 0.02
    python -m experiments.train_ppo --steps 200000 --seed 0 --time-budget 250   # resumable: re-run to continue

Saves (never into results/m3):  results/m4/checkpoints/*.zip, logs/*.csv, config_*.json, eval_*.json / .csv,
training-curve PNG.  Evaluation = Member 2's ``evaluate_policy`` on the TEST students (seed base 30000).
"""
import argparse
import os

import numpy as np

from experiments.m4.m4_common import (Clock, cfg_tag, eval_checkpoint, fit_ppo, load_curve, metadata, mpl, run_tag,
                                   write_csv, write_json, METRICS)
from src.agents.ppo.agent import PPOConfig

MILESTONES = (10_000, 25_000, 50_000, 100_000, 150_000, 200_000)


def build_parser():
    d = PPOConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=d.steps)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", help="several independent seeds (overrides --seed)")
    p.add_argument("--profile", default=None, help="fast|slow|forgetful|careless (default: mixed population)")
    p.add_argument("--out", default="results/m4")
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--eval-split", default="test", choices=["test", "validation"])
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--n-steps", type=int, default=d.n_steps, help="rollout steps per update")
    p.add_argument("--batch", type=int, default=d.batch_size)
    p.add_argument("--epochs", type=int, default=d.n_epochs)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--gae-lambda", type=float, default=d.gae_lambda)
    p.add_argument("--clip-range", type=float, default=d.clip_range)
    p.add_argument("--ent-coef", type=float, default=d.ent_coef)
    p.add_argument("--vf-coef", type=float, default=d.vf_coef)
    p.add_argument("--max-grad-norm", type=float, default=d.max_grad_norm)
    p.add_argument("--net-arch", type=int, nargs="+", default=d.net_arch, help="hidden sizes of actor AND critic")
    p.add_argument("--no-mask", action="store_true", help="ablation: PPO sees all 80 actions as available")
    p.add_argument("--no-forgetting", action="store_true", help="ablation: MainLearningEnv(forgetting=False)")
    p.add_argument("--alpha", type=float, default=None, help="override reward weight alpha (default 20.0)")
    p.add_argument("--label", default=None, help="run label used in file names (default: mixed or the profile)")
    p.add_argument("--milestones", type=int, nargs="*", default=list(MILESTONES))
    p.add_argument("--time-budget", type=float, default=None, help="seconds; stop cleanly and resume on next call")
    return p


def config_from_args(a) -> PPOConfig:
    return PPOConfig(steps=a.steps, lr=a.lr, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs, gamma=a.gamma,
                     gae_lambda=a.gae_lambda, clip_range=a.clip_range, ent_coef=a.ent_coef, vf_coef=a.vf_coef,
                     max_grad_norm=a.max_grad_norm, net_arch=list(a.net_arch), use_masking=not a.no_mask)


def env_kwargs_from_args(a) -> dict:
    kw = {}
    if a.profile:
        kw["profile"] = a.profile
    if a.no_forgetting:
        kw["forgetting"] = False
    if a.alpha is not None:
        kw["alpha"] = a.alpha
    return kw


def plot_training(tag, out_dir):
    plt = mpl()
    xs, ys = load_curve(f"{out_dir}/logs/ppo_train_{tag}.csv", y="reward")
    xg, yg = load_curve(f"{out_dir}/logs/ppo_train_{tag}.csv", y="mastery_gain_assessed")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(xs, ys); ax[0].set(title="Training episode reward (50-ep moving avg)", xlabel="env steps", ylabel="reward")
    ax[1].plot(xg, yg, color="C2"); ax[1].set(title="Assessed mastery gain per episode", xlabel="env steps")
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    os.makedirs(f"{out_dir}/plots", exist_ok=True)
    fig.savefig(f"{out_dir}/plots/curves_{tag}.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg, kw = config_from_args(a), env_kwargs_from_args(a)
    label = a.label or a.profile or "mixed"
    clock = Clock(a.time_budget)
    for seed in (a.seeds if a.seeds else [a.seed]):
        tag = run_tag(label, seed, cfg)
        st = fit_ppo(label, seed, cfg, a.out, kw, clock, milestones=a.milestones)
        if not st["done"]:
            print(f"PARTIAL {tag}: {st['timesteps']}/{cfg.steps} steps - re-run the same command to resume")
            return 2
        eval_p = f"{a.out}/eval_{tag}.json"
        if not os.path.exists(eval_p):
            summ = eval_checkpoint(f"{a.out}/checkpoints/ppo_{tag}_final.zip", a.eval_episodes, a.eval_split, kw,
                                   use_mask=cfg.use_masking)
            write_json(eval_p, {"maskable_ppo": summ, "split": a.eval_split, "episodes": a.eval_episodes,
                                "config": cfg.as_dict(), "env_kwargs": kw, "seed": seed,
                                "train_steps": st["timesteps"]})
            write_csv(f"{a.out}/eval_{tag}.csv", [{"metric": m, "mean": summ[m][0], "ci95_students": summ[m][1]}
                                                  for m in METRICS])
            write_json(f"{a.out}/config_{tag}.json", {"config": cfg.as_dict(), "env_kwargs": kw, "seed": seed,
                                                       "meta": metadata({"state": st})})
        plot_training(tag, a.out)
        s = __import__("json").load(open(eval_p))["maskable_ppo"]
        print(f"{tag}: reward {s['cumulative_reward'][0]:.2f}±{s['cumulative_reward'][1]:.2f}  gain {s['learning_gain'][0]:.3f}"
              f"  viol {s['prereq_violation_rate'][0]:.3f}  frustr {s['frustration_rate'][0]:.3f}"
              f"  reach {s['mastery_reach_rate'][0]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
