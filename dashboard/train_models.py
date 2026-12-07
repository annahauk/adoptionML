"""Train the models the dashboard uses and save them to dashboard/models/.

Run once from the repo root (takes ~5 minutes):

    /opt/homebrew/anaconda3/bin/python dashboard/train_models.py

This mirrors final_evaluation/01_test_set_evaluation.ipynb exactly:
  * same leakage-safe intake-time features (utils.FEATURES),
  * same tuned hyperparameters (outcome_pred/results, length_of_stay/results),
  * trained on every completed stay before 2023, scored on the 2023-25 test set.

Test-set scores are saved too, so the app can turn a raw model score into
"how this animal ranks against real 2023-25 intakes" and report how well a
flag at that rank worked on held-out data.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils  # noqa: E402

OUT = Path(__file__).resolve().parent / "models"
LONG_STAY = ["1-3 months", "3+ months"]          # "long stay" = 30+ days
TOP_K = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]


def tuned(est, results_dir: Path, slug: str):
    params = json.loads((results_dir / f"{slug}_tuned.json").read_text())["best_params"]
    return utils.with_params(est, params)


def fit(est, tr, target):
    return Pipeline([("pre", utils.make_preprocessor()), ("model", est)]).fit(tr[utils.FEATURES], tr[target])


def screening(score: np.ndarray, y: np.ndarray) -> list[dict]:
    """Flag the top k% of test animals by score: how many true cases are caught?"""
    order = np.argsort(-score)
    rows = []
    for k in TOP_K:
        n = int(len(score) * k)
        hit = int(y[order[:n]].sum())
        rows.append({"top": k, "flagged": n, "precision": hit / n, "recall": hit / int(y.sum()),
                     "threshold": float(score[order[n - 1]])})
    return rows


def main() -> None:
    OUT.mkdir(exist_ok=True)
    ep = utils.load_austin_episodes()
    tasks = {
        "outcome": dict(df=utils.model_frame(ep, "outcome"), target="outcome_group",
                        results=ROOT / "outcome_pred" / "results"),
        "los": dict(df=utils.model_frame(ep, "los"), target="los_bin",
                    results=ROOT / "length_of_stay" / "results"),
    }
    meta: dict = {"trained_on": "completed stays with intake before 2023-01-01",
                  "tested_on": "", "models": {}, "screening": {}, "reference_scores": {}}

    for task, t in tasks.items():
        tr, _, te = utils.time_group_split(t["df"], val_start=utils.TEST_START, test_start=utils.TEST_START)
        meta["tested_on"] = f"{te['intake_dt'].min():%b %Y} – {te['intake_dt'].max():%b %Y} ({len(te):,} stays)"
        models = {
            "rf": tuned(RandomForestClassifier(n_jobs=-1, random_state=utils.SEED), t["results"], "random_forest"),
            "gb": tuned(HistGradientBoostingClassifier(random_state=utils.SEED), t["results"], "gradient_boosting"),
        }
        for key, est in models.items():
            t0 = time.time()
            pipe = fit(est, tr, t["target"])
            proba = pd.DataFrame(pipe.predict_proba(te[utils.FEATURES]), columns=pipe.classes_)
            pred = proba.idxmax(axis=1)
            y = te[t["target"]].to_numpy()
            path = OUT / f"{task}_{key}.joblib"
            joblib.dump(pipe, path, compress=3)
            meta["models"][f"{task}_{key}"] = {
                "n_train": len(tr), "n_test": len(te),
                "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                "classes": list(pipe.classes_), "size_mb": round(path.stat().st_size / 1e6, 1),
            }
            print(f"{task:8s} {key}: acc {meta['models'][f'{task}_{key}']['accuracy']:.3f} "
                  f"macro-F1 {meta['models'][f'{task}_{key}']['macro_f1']:.3f} "
                  f"| {time.time() - t0:.0f}s | {path.stat().st_size / 1e6:.0f} MB", flush=True)

            # Risk scores used by the app, and how a top-k% flag did on test.
            if task == "outcome":
                s, yb, name = proba["Euthanasia"].to_numpy(), (y == "Euthanasia"), "at_risk"
            else:
                s, yb, name = proba[LONG_STAY].sum(axis=1).to_numpy(), np.isin(y, LONG_STAY), "long_stay"
            meta["screening"][f"{name}_{key}"] = {"base_rate": float(yb.mean()), "n_cases": int(yb.sum()),
                                                  "rows": screening(s, yb)}
            meta["reference_scores"][f"{name}_{key}"] = np.quantile(s, np.linspace(0, 1, 1001)).tolist()

    # Option lists for the intake form (from training-era data only).
    tr_all = ep[ep["intake_dt"] < utils.TEST_START]
    opts = {}
    for col in ["intake_type", "intake_condition", "sex_intake", "found_city"]:
        vc = tr_all[col].dropna().value_counts()
        opts[col] = vc[vc >= 50].index.tolist()
    for species in utils.ANIMAL_TYPES:
        sub = tr_all[tr_all["animal_type"] == species]
        for col in ["breed", "color"]:
            vc = sub[col].dropna().value_counts()
            opts[f"{col}_{species}"] = vc[vc >= 20].index.tolist()
    meta["options"] = opts
    meta["data_end"] = str(ep["intake_dt"].max())

    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
