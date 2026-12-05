"""Select the tracer's continuous-mastery initial prior using a unchanged E9 zpd_tutor evaluation policy on validation students only."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from src.environment import MainLearningEnv, student_seeds
from experiments.probe_policies import POLICIES

CANDIDATES=(0.0,0.15,0.25,0.35,0.45,0.55,0.65,0.72)

def evaluate(prior: float, seeds: list[int]) -> dict:
    env=MainLearningEnv()
    estimates=[]; truths=[]
    for seed in seeds:
        _,info=env.reset(seed=seed)
        for k in range(env.n_topics):
            env.tracer.belief[k]=env.tracer._point_mass(prior)
        env.tracer._refresh()
        rng=np.random.default_rng(seed+7_777_777)
        for _ in range(env.horizon):
            action=POLICIES["zpd_tutor"](env,info,rng)
            _,_,term,trunc,info=env.step(action)
            if term or trunc: break
        estimates.extend(env.tracer.p.tolist())
        truths.extend(env.student.mastery.tolist())
    est=np.asarray(estimates); true=np.asarray(truths)
    return {"initial_prior":prior,"n_students":len(seeds),"mae":float(np.abs(est-true).mean()),
            "corr":float(np.corrcoef(est,true)[0,1]),"bias":float((est-true).mean())}

def main():
    seeds=student_seeds("validation")
    rows=[evaluate(p,seeds) for p in CANDIDATES]
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/"results/m1/tracer_prior_validation.csv",index=False)
    # Predeclared calibration objective: minimum validation MAE; correlation is diagnostic only.
    chosen=out.sort_values(["mae","initial_prior"],ascending=[True,True]).iloc[0]
    summary={"selection_split":"validation","evaluation_split":"independent test",
             "selection_objective":"minimum pooled endpoint MAE under the unchanged E9 zpd_tutor evaluation policy; correlation is diagnostic",
             "candidate_priors":list(CANDIDATES),"n_validation_students":len(seeds),
             "selected_initial_prior":float(chosen.initial_prior),
             "selected_validation_mae":float(chosen["mae"]),"selected_validation_corr":float(chosen["corr"]),
             "baseline_zero_prior_mae":float(out.loc[out.initial_prior==0.0,"mae"].iloc[0]),
             "baseline_zero_prior_corr":float(out.loc[out.initial_prior==0.0,"corr"].iloc[0])}
    (ROOT/"results/m1/tracer_prior_validation_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
