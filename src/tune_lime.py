"""Choose LIME's kernel width and sample count on validation-year rows.

For each setting, 30 validation observations are explained twice (two seeds).
Recorded: local fidelity, the surrogate's error at the observation, top-3
agreement with SHAP, and how much the explanation changes between seeds.
The test year is not used.

Run:  python src/tune_lime.py
"""
from __future__ import annotations

import pathlib

import joblib
import numpy as np
import pandas as pd

import data as D
import explain as E

ROOT = pathlib.Path(__file__).resolve().parents[1]


def top3(w):
    return set(np.argsort(-np.abs(w))[:3])


def main() -> None:
    pipe = joblib.load(ROOT / "artifacts" / "model.joblib")
    train, val, _ = D.split_by_date(D.load_clean())
    X_train, _ = D.xy(train)
    X_val, _ = D.xy(val)
    rows = X_val.sample(30, random_state=7)
    shap_explainer = E.build_shap_explainer(pipe)
    records = []
    for width in [1.0, 1.25, 1.5, 2.0, 3.52]:  # 3.52 is LIME's default for 22 features
        lime_explainer = E.build_lime_explainer(pipe, X_train, kernel_width=width)
        for n in [5000, 15000]:
            per_row = []
            for i in range(len(rows)):
                x = rows.iloc[[i]]
                a = E.explain_lime(pipe, lime_explainer, x, seed=0, num_samples=n)
                b = E.explain_lime(pipe, lime_explainer, x, seed=1, num_samples=n)
                s = E.explain_shap(pipe, shap_explainer, x)
                per_row.append({
                    "r2": a["r2"],
                    "abs_surrogate_error": abs(a["surrogate_prediction"] - a["model_prediction"]),
                    "top3_agreement_with_shap": E.agreement(a["weights"], s["values"])["top_k_agreement"],
                    "seed_weight_correlation": np.corrcoef(a["weights"], b["weights"])[0, 1],
                    "seed_top3_overlap": len(top3(a["weights"]) & top3(b["weights"])) / 3,
                })
            row = {"kernel_width": width, "num_samples": n, **pd.DataFrame(per_row).mean().round(4).to_dict()}
            records.append(row)
            print(row, flush=True)
    pd.DataFrame(records).to_csv(ROOT / "experiments" / "lime_settings.csv", index=False)


if __name__ == "__main__":
    main()
