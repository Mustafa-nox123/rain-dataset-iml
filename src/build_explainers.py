"""Build and save the explainer artifacts the app loads.

Writes to artifacts/:
  lime_explainer.joblib   LIME sampling statistics, fitted on train + validation rows
  shap_explainer.joblib   TreeSHAP explainer for the saved LightGBM model
  meta.json               input schema, valid ranges, threshold and settings

Run:  python src/build_explainers.py   (after src/train.py)
"""
from __future__ import annotations

import importlib.metadata
import json
import pathlib

import joblib
import pandas as pd

import data as D
import explain as E

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    pipe = joblib.load(ARTIFACTS / "model.joblib")
    train, val, _ = D.split_by_date(D.load_clean())
    background = pd.concat([train, val])  # the rows the model was fitted on; never the test year
    X, y = D.xy(background)

    joblib.dump(E.build_lime_explainer(pipe, X), ARTIFACTS / "lime_explainer.joblib", compress=3)
    joblib.dump(E.build_shap_explainer(pipe), ARTIFACTS / "shap_explainer.joblib", compress=3)

    results = json.loads((ROOT / "experiments" / "final_results.json").read_text())
    selected = results["selected_model"]
    numeric = [c for c in D.NUMERIC if c != "Month"]
    meta = {
        "model": selected,
        "features": D.FEATURES,
        "categorical": dict(zip(D.CATEGORICAL, E.category_levels(pipe))),
        "numeric": {
            c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median()),
                "missing_share": round(float(X[c].isna().mean()), 4)}
            for c in numeric
        },
        "threshold": results[selected]["threshold"],
        "base_rate": round(float(y.mean()), 4),
        "output_scale": E.OUTPUT_SCALE,
        "lime": {"kernel_width": E.LIME_KERNEL_WIDTH, "num_samples": E.LIME_NUM_SAMPLES, "seed": E.LIME_SEED,
                 "mode": "regression on log-odds, quartile bins plus a 'not recorded' bin"},
        "fitted_on": {"from": str(background["Date"].min().date()), "to": str(background["Date"].max().date()),
                      "rows": int(len(background))},
        "test_metrics": results[selected]["test"],
        "versions": {p: importlib.metadata.version(p)
                     for p in ["scikit-learn", "lightgbm", "shap", "lime", "numpy", "pandas"]},
    }
    (ARTIFACTS / "meta.json").write_text(json.dumps(meta, indent=2))
    print("saved explainers and meta.json")


if __name__ == "__main__":
    main()
