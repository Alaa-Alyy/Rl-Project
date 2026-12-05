"""Validation-only 2x2 ablation for the tutor/random-valid reward comparison."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from src.environment import MainLearningEnv, student_seeds
from experiments.probe_policies import POLICIES, run_episode

def main():
    rows=[]
    seeds=student_seeds("validation")
    for prior in (0.0,0.55):
        for lam in (0.60,0.15):
            env=MainLearningEnv()
            env.cfg.tracer_initial_mastery_prior=prior
            env.cfg.reward.lam=lam
            for policy in ("zpd_tutor","random_valid"):
                for seed in seeds:
                    result=run_episode(env,POLICIES[policy],seed)
                    rows.append({"initial_prior":prior,"lambda":lam,"policy":policy,"seed":seed,
                                 **result})
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/"results/m1/reward_policy_ablation_validation.csv",index=False)
    summary=frame.groupby(["initial_prior","lambda","policy"]).agg(
        mean_return=("discounted_return","mean"),mean_true_gain=("true_gain","mean"),
        mean_time_cost=("sum_time_cost","mean"),mean_challenge_penalty=("sum_challenge_penalty","mean"),
        mean_steps=("steps","mean")).reset_index()
    summary.to_csv(ROOT/"results/m1/reward_policy_ablation_summary.csv",index=False)
    import matplotlib.pyplot as plt
    labels=[f"prior={r.initial_prior:.2f}, lambda={r['lambda']:.2f}" for _,r in summary[summary.policy=="zpd_tutor"].iterrows()]
    tutor=summary[summary.policy=="zpd_tutor"].set_index(["initial_prior","lambda"])
    random=summary[summary.policy=="random_valid"].set_index(["initial_prior","lambda"])
    keys=list(tutor.index)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    x=range(len(keys)); width=.36
    for ax,metric,title in zip(axes,("mean_return","mean_true_gain"),("Discounted return","True mastery gain")):
        ax.bar([i-width/2 for i in x],[tutor.loc[k,metric] for k in keys],width,label="zpd_tutor",color="#2a9d8f")
        ax.bar([i+width/2 for i in x],[random.loc[k,metric] for k in keys],width,label="random_valid",color="#e9c46a")
        ax.set_xticks(list(x),labels,rotation=25,ha="right"); ax.set_title(title); ax.grid(axis="y",alpha=.25); ax.legend()
    fig.suptitle("Validation-only 2x2 ablation: initial prior and time-cost weight")
    fig.tight_layout(); fig.savefig(ROOT/"results/m1/figures/fig_reward_policy_ablation.png",dpi=150); plt.close(fig)
    print(summary.to_string(index=False))
if __name__=="__main__": main()
