"""Calibrate the student simulator on the ASSISTments 2009-2010 Skill Builder data.

Dataset (public, free for research use; read its terms on the official page):
    ASSISTments 2009-2010 "Skill Builder" data set
    Official page : https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010
    File          : skill_builder_data_corrected.csv (the page also links the
                    original skill_builder_data.csv; the corrected version
                    removes duplicated rows)
    Reference     : Feng, Heffernan & Koedinger (2009), User Modeling and
                    User-Adapted Interaction 19(3).
    Convenience mirror used in the pyBKT tutorial (a pre-processed subset):
                    https://raw.githubusercontent.com/CAHLR/pyBKT-examples/master/data/as.csv

Usage
    # 1) download the CSV yourself from the official page, then
    python -m src.environment.calibration.calibrate_assistments --data path/to/skill_builder_data_corrected.csv
    # or let the script fetch the pyBKT mirror (explicit opt-in):
    python -m src.environment.calibration.calibrate_assistments --download
    # pipeline self-test on SYNTHETIC data with known parameters:
    python -m src.environment.calibration.calibrate_assistments --synthetic-check

Pipeline
    1. load and validate the columns (user_id, skill_name, correct, order_id; 'original' optional)
    2. clean: drop missing skill/correctness, non-binary correctness, scaffolding rows
       (original == 0), and repeated BKT observation keys after checking labels agree;
       order each student's interactions by order_id
    3. keep skills with enough students; optionally the K largest ones
    4. STUDENT-LEVEL train/test split (no student appears in both -> no leakage)
    5. fit BKT per skill with pyBKT (forgets=True by default); fallback: calibration/bkt_em.py
    6. evaluate on the held-out students (AUC, RMSE) against a per-skill mean baseline
    7. summarise population parameters (median across skills) + per-skill table
    8. Auxiliary Rasch-style moments: observed skill difficulty is
       -logit(smoothed accuracy), and student ability spread is estimated by
       subtracting binomial sampling variance from observed logit variance.
       Runtime curriculum difficulty is the separate heuristic
       b = (0.5 - per-skill BKT prior) * 3, multiplied by the saved global scale.
    9. save calibration/results/assistments_population_params.json, which
       env.config.load_population_params() picks up automatically.

Mapping to the two environments: both curricula are mathematics curricula,
and exact topic names are matched to ASSISTments skill rows. MainLearningEnv's
hidden StudentSimulator uses the population-median BKT rates after applying the
selected student-profile multipliers; its KnowledgeTracer uses per-topic rows
for guess/slip response likelihoods and learn/forget updates, with prior also
serving as the forgetting baseline. The CSV prior is not the tracer's continuous
initial-mastery prior. StudentEnv uses per-topic learn/forget rates scaled by
its tabular profile; it does not use guess/slip in its transition model, and its
continuous IRT-style difficulty does not enter the tabular P/R kernel. The
per-skill prior does feed the curriculum difficulty heuristic, which is used
by MainLearningEnv. These are distinct, intentional parameter routes.

The saved fit contains 30 skills. The cleaning rule first requires at least 50
distinct students per skill, sorts eligible skills by student coverage, then
keeps the first K; the saved row count and reproduced cleaning counts indicate
K=30 for this artifact (the CLI default is 40). This covers the project's 20
unique MainLearningEnv topics plus ten other eligible skills. The historical
reason for choosing a cap of 30, and the exact num_fits invocation, were not
saved, so they should not be inferred. The public 2009-2010 data provides
within-domain historical estimates, not evidence that rates generalise to
current learners or other courses. Population medians and IRT-style spread are
simulation summaries, not substitutes for matched per-skill rows.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.environment.config import CALIBRATION_SEED, CALIBRATED_PARAMS_PATH  # noqa: E402
from src.environment.curriculum import MAIN_CURRICULUM  # noqa: E402

OFFICIAL_PAGE = ("https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/"
                 "skill-builder-data-2009-2010")
PYBKT_MIRROR = "https://raw.githubusercontent.com/CAHLR/pyBKT-examples/master/data/as.csv"
REQUIRED = ("user_id", "correct", "order_id")


# ---------------------------------------------------------------------------
# 1-3. loading, validation, cleaning
# ---------------------------------------------------------------------------
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}; found {list(df.columns)[:15]}...")
    if "skill_name" not in df.columns and "skill_id" not in df.columns:
        raise ValueError("dataset needs a 'skill_name' or 'skill_id' column")
    return df


def clean_dataset(df: pd.DataFrame, min_students: int = 50, max_skills: Optional[int] = None
                  ) -> Tuple[pd.DataFrame, Dict[str, int]]:
    report = {"rows_raw": int(len(df))}
    skill_col = "skill_name" if "skill_name" in df.columns else "skill_id"
    df = df.copy()
    df["skill_name"] = df[skill_col].astype("string")
    df = df.dropna(subset=["skill_name", "correct", "user_id", "order_id"])
    df = df[df["skill_name"].str.strip() != ""]
    report["rows_after_missing"] = int(len(df))
    df = df[df["correct"].isin([0, 1])]
    df["correct"] = df["correct"].astype(int)
    report["rows_after_binary_correct"] = int(len(df))
    if "original" in df.columns:
        df = df[df["original"] == 1]          # main problems only; scaffolding steps removed
    report["rows_after_original_filter"] = int(len(df))
    dedup_key = ["user_id", "order_id", "skill_name"]
    label_counts = df.groupby(dedup_key, sort=False)["correct"].nunique()
    conflicting_groups = int((label_counts > 1).sum())
    if conflicting_groups:
        raise ValueError(
            f"dataset: {conflicting_groups} repeated "
            "(user_id, order_id, skill_name) groups have conflicting correctness labels"
        )
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset=dedup_key)
    report["rows_after_dedup"] = int(len(df))
    counts = df.groupby("skill_name")["user_id"].nunique()
    keep = counts[counts >= min_students].sort_values(ascending=False)
    if max_skills is not None:
        keep = keep.head(max_skills)
    df = df[df["skill_name"].isin(keep.index)]
    df = df.sort_values(["user_id", "order_id"]).reset_index(drop=True)
    report.update(rows_final=int(len(df)), students=int(df["user_id"].nunique()),
                  skills=int(df["skill_name"].nunique()))
    return df, report


def student_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = CALIBRATION_SEED):
    """Split by student id so no student contributes to both sets."""
    users = np.array(sorted(df["user_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    n_test = int(round(test_frac * len(users)))
    test_users = set(users[:n_test].tolist())
    is_test = df["user_id"].isin(test_users)
    return df[~is_test].copy(), df[is_test].copy()


# ---------------------------------------------------------------------------
# 5-6. BKT fitting and evaluation
# ---------------------------------------------------------------------------
def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney U) without sklearn."""
    y = np.asarray(y)
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks of ties
    sp = np.asarray(p)[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _bkt_predict(seq: np.ndarray, prior, learn, guess, slip, forget) -> np.ndarray:
    """One-step-ahead P(correct) for a single answer sequence."""
    p = prior
    preds = np.empty(len(seq))
    for t, o in enumerate(seq):
        preds[t] = p * (1 - slip) + (1 - p) * guess
        post = p * (1 - slip) / preds[t] if o else p * slip / (1 - preds[t])
        p = post * (1 - forget) + (1 - post) * learn
    return preds


def fit_with_pybkt(train: pd.DataFrame, forgets: bool, num_fits: int, seed: int) -> pd.DataFrame:
    from pyBKT.models import Model  # imported lazily so the env never depends on pyBKT

    # parallel=False: pyBKT's multiprocessing pool re-spawns this module on
    # Windows and exhausted memory; sequential fitting is slower but safe.
    model = Model(seed=seed, num_fits=num_fits, parallel=False)
    cols = {"order_id": "order_id", "skill_name": "skill_name", "correct": "correct", "user_id": "user_id"}
    model.fit(data=train[list(cols)], forgets=forgets, defaults=cols)
    params = model.params().reset_index()
    table = params.pivot_table(index="skill", columns="param", values="value", aggfunc="first")
    table = table.rename_axis(None, axis=1).reset_index().rename(columns={"skill": "skill_name"})
    if "forgets" not in table.columns:
        table["forgets"] = 0.0
    return table[["skill_name", "prior", "learns", "guesses", "slips", "forgets"]]


def fit_with_em(train: pd.DataFrame, forgets: bool, seed: int) -> pd.DataFrame:
    from src.environment.calibration.bkt_em import fit_bkt_em

    rows = []
    for skill, g in train.groupby("skill_name"):
        seqs = [grp["correct"].to_numpy() for _, grp in g.groupby("user_id")]
        res = fit_bkt_em(seqs, forgets=forgets, seed=seed)
        rows.append({"skill_name": skill, **{k: res[k] for k in ("prior", "learns", "guesses", "slips", "forgets")}})
    return pd.DataFrame(rows)


def evaluate(table: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> Dict[str, float]:
    params = table.set_index("skill_name")
    base = train.groupby("skill_name")["correct"].mean()
    ys, ps, pb = [], [], []
    for (skill, _), g in test.groupby(["skill_name", "user_id"], sort=False):
        if skill not in params.index:
            continue
        r = params.loc[skill]
        seq = g["correct"].to_numpy()
        ys.append(seq)
        ps.append(_bkt_predict(seq, r.prior, r.learns, r.guesses, r.slips, r.forgets))
        pb.append(np.full(len(seq), base.get(skill, train["correct"].mean())))
    y, p, b = (np.concatenate(v) for v in (ys, ps, pb))
    return {"test_rows": int(len(y)), "bkt_auc": _auc(y, p), "bkt_rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "baseline_auc": _auc(y, b), "baseline_rmse": float(np.sqrt(np.mean((y - b) ** 2)))}


# ---------------------------------------------------------------------------
# 8. IRT initialisation
# ---------------------------------------------------------------------------
def irt_moments(train: pd.DataFrame, min_answers: int = 20) -> Dict[str, float]:
    """Rasch-style moments: skill difficulty spread and student ability spread.

    b_s = -logit(smoothed accuracy of skill s); theta_u = logit(smoothed accuracy of student u).
    Ability variance is corrected for binomial noise (method of moments):
        var(theta) ~= var_obs(logit acc) - mean(1 / (n p (1 - p))).
    """
    def logit(p):
        return np.log(p / (1 - p))

    s = train.groupby("skill_name")["correct"].agg(["sum", "count"])
    acc_s = (s["sum"] + 1) / (s["count"] + 2)
    b = -logit(acc_s.to_numpy())
    u = train.groupby("user_id")["correct"].agg(["sum", "count"])
    u = u[u["count"] >= min_answers]
    acc_u = ((u["sum"] + 1) / (u["count"] + 2)).to_numpy()
    th = logit(acc_u)
    noise = np.mean(1.0 / (u["count"].to_numpy() * acc_u * (1 - acc_u)))
    ability_var = max(0.05, th.var(ddof=1) - noise)
    curr_sd = float(np.std(MAIN_CURRICULUM.difficulties(), ddof=1))
    return {"skill_difficulty_sd": float(b.std(ddof=1)), "skill_difficulty_mean": float(b.mean()),
            "ability_sd": float(np.sqrt(ability_var)), "ability_sd_observed": float(th.std(ddof=1)),
            "students_for_ability": int(len(u)),
            "difficulty_scale": float(b.std(ddof=1) / curr_sd)}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def calibrate(df: pd.DataFrame, out_dir: Path, source: str, forgets: bool = True, num_fits: int = 5,
              min_students: int = 50, max_skills: Optional[int] = 40, use_pybkt: bool = True,
              write_population: bool = True) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean, report = clean_dataset(df, min_students=min_students, max_skills=max_skills)
    train, test = student_split(clean)
    assert not set(train["user_id"]) & set(test["user_id"]), "student leakage between train and test"
    fitter = "pyBKT"
    if use_pybkt:
        try:
            table = fit_with_pybkt(train, forgets, num_fits, CALIBRATION_SEED)
        except ImportError:
            fitter = "bkt_em (pyBKT not installed)"
            table = fit_with_em(train, forgets, CALIBRATION_SEED)
    else:
        fitter = "bkt_em"
        table = fit_with_em(train, forgets, CALIBRATION_SEED)
    table.to_csv(out_dir / "per_skill_bkt_params.csv", index=False)
    metrics = evaluate(table, train, test)
    irt = irt_moments(train)
    summary = {c: float(table[c].median()) for c in ("prior", "learns", "guesses", "slips", "forgets")}
    iqr = {c: [float(table[c].quantile(0.25)), float(table[c].quantile(0.75))]
           for c in ("prior", "learns", "guesses", "slips", "forgets")}
    population = {
        "source": source,
        "fitter": fitter,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "prior": summary["prior"], "learn": summary["learns"], "guess": summary["guesses"],
        "slip": summary["slips"], "forget": summary["forgets"],
        "interquartile_ranges": iqr,
        "ability_sd": irt["ability_sd"], "difficulty_scale": irt["difficulty_scale"],
        "irt": irt, "cleaning": report, "evaluation": metrics,
        "split": {"by": "user_id", "test_frac": 0.2, "seed": CALIBRATION_SEED,
                  "train_students": int(train["user_id"].nunique()), "test_students": int(test["user_id"].nunique())},
        "forgets_fitted": bool(forgets),
        "fit_settings": {
            "min_students": min_students,
            "max_skills": max_skills,
            "pybkt_requested": bool(use_pybkt),
            "pybkt_num_fits_requested": num_fits if use_pybkt else None,
            "pybkt_num_fits_used": num_fits if fitter == "pyBKT" else None,
        },
    }
    with open(out_dir / "calibration_summary.json", "w", encoding="utf-8") as fh:
        json.dump(population, fh, indent=2)
    if write_population:
        CALIBRATED_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CALIBRATED_PARAMS_PATH, "w", encoding="utf-8") as fh:
            json.dump(population, fh, indent=2)
    return population


def make_synthetic_assistments_like(n_students: int = 600, n_skills: int = 8, seed: int = 0):
    """SYNTHETIC data in the ASSISTments column layout with KNOWN BKT parameters.

    Used only to test the pipeline (parameter recovery). Never used as if it
    were real data.
    """
    from src.environment.calibration.bkt_em import simulate_bkt

    rng = np.random.default_rng(seed)
    rows, truth = [], []
    order = 0
    for s in range(n_skills):
        tp = dict(prior=rng.uniform(0.1, 0.5), learn=rng.uniform(0.08, 0.3), guess=rng.uniform(0.1, 0.25),
                  slip=rng.uniform(0.05, 0.15), forget=0.0)
        truth.append({"skill_name": f"synthetic_skill_{s}", **tp})
        users = rng.choice(n_students, size=int(n_students * 0.6), replace=False)
        seqs = simulate_bkt(len(users), int(rng.integers(6, 15)), seed=int(rng.integers(1 << 30)), **tp)
        for u, seq in zip(users, seqs):
            for c in seq:
                order += 1
                rows.append({"order_id": order, "user_id": int(u), "skill_name": f"synthetic_skill_{s}",
                             "correct": c, "original": 1})
    return pd.DataFrame(rows), pd.DataFrame(truth)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="path to skill_builder_data(_corrected).csv")
    ap.add_argument("--download", action="store_true", help=f"fetch the pyBKT mirror {PYBKT_MIRROR}")
    ap.add_argument("--synthetic-check", action="store_true", help="run the pipeline on synthetic data")
    ap.add_argument("--no-forgets", action="store_true", help="fit standard BKT without forgetting")
    ap.add_argument("--max-skills", type=int, default=40)
    ap.add_argument("--min-students", type=int, default=50)
    ap.add_argument("--num-fits", type=int, default=5)
    ap.add_argument("--em", action="store_true", help="use the built-in EM fitter instead of pyBKT")
    args = ap.parse_args(argv)

    out = ROOT / "data" / "m1" / "calibration"
    if args.synthetic_check:
        df, truth = make_synthetic_assistments_like(seed=CALIBRATION_SEED)
        res_dir = out / "synthetic_recovery_check"
        pop = calibrate(df, res_dir, source="SYNTHETIC_RECOVERY_CHECK (not real data)", forgets=False,
                        num_fits=args.num_fits, min_students=20, max_skills=None, use_pybkt=not args.em,
                        write_population=False)
        fitted = pd.read_csv(res_dir / "per_skill_bkt_params.csv").merge(truth, on="skill_name")
        for p, t in (("prior", "prior"), ("learns", "learn"), ("guesses", "guess"), ("slips", "slip")):
            fitted[f"abs_err_{t}"] = (fitted[p] - fitted[t]).abs()
        fitted.to_csv(res_dir / "recovery_vs_truth.csv", index=False)
        print(fitted[[c for c in fitted.columns if c.startswith("abs_err")]].describe().round(3))
        print(json.dumps(pop["evaluation"], indent=2))
        return
    if args.download:
        path = ROOT / "data" / "m1" / "raw" / "as.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            import urllib.request
            print(f"downloading {PYBKT_MIRROR} -> {path}")
            urllib.request.urlretrieve(PYBKT_MIRROR, path)
        args.data = path
    if args.data is None:
        ap.error(f"give --data (download from {OFFICIAL_PAGE}), --download or --synthetic-check")
    df = load_dataset(args.data)
    pop = calibrate(df, out, source=f"ASSISTments skill builder 2009-2010 ({args.data.name})",
                    forgets=not args.no_forgets, num_fits=args.num_fits, min_students=args.min_students,
                    max_skills=args.max_skills, use_pybkt=not args.em)
    print(json.dumps({k: pop[k] for k in ("prior", "learn", "guess", "slip", "forget", "ability_sd",
                                          "difficulty_scale", "evaluation")}, indent=2))
    print(f"saved {CALIBRATED_PARAMS_PATH}")


if __name__ == "__main__":
    main()
