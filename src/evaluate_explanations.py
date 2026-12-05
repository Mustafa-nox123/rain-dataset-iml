"""Evaluate the explanation pipeline on randomly chosen test observations.

Loads the saved model and explainers (nothing is refitted) and writes to experiments/:
  explanation_eval.csv      one row per observation: fidelity, SHAP error, agreement
  explanation_details.json  full LIME weights and SHAP values per observation
  seed_stability.csv        two observations, each explained with five LIME seeds

The brief mentions both 30 and 50 observations, so 50 are drawn with a fixed
seed and the first 30 drawn form the 30-observation subset.

Run:  python src/evaluate_explanations.py   (after src/build_explainers.py)
"""
from __future__ import annotations

import json
import pathlib

import joblib
import numpy as np
import pandas as pd

import data as D
import explain as E

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARTIFACTS, EXPERIMENTS = ROOT / "artifacts", ROOT / "experiments"
N_OBSERVATIONS, SAMPLE_SEED = 50, 42
STABILITY_SEEDS = [0, 1, 2, 3, 4]


def main() -> None:
    pipe = joblib.load(ARTIFACTS / "model.joblib")
    lime_explainer = joblib.load(ARTIFACTS / "lime_explainer.joblib")
    shap_explainer = joblib.load(ARTIFACTS / "shap_explainer.joblib")
    _, _, test = D.split_by_date(D.load_clean())
    sample = test.sample(N_OBSERVATIONS, random_state=SAMPLE_SEED)

    rows, details = [], []
    for order, (idx, obs) in enumerate(sample.iterrows()):
        x = obs[D.FEATURES].to_frame().T.astype(test[D.FEATURES].dtypes.to_dict())
        r = E.explain(pipe, lime_explainer, shap_explainer, x)
        lime, shap_, agree = r["lime"], r["shap"], r["agreement"]
        rows.append({
            "order": order, "in_first_30": order < 30, "test_index": int(idx),
            "date": str(obs["Date"].date()), "location": obs["Location"],
            "actual_rain": int(obs[D.TARGET]), "probability": r["probability"], "log_odds": r["log_odds"],
            "n_missing": int(x.isna().sum(axis=1).iloc[0]),
            "lime_r2": lime["r2"], "lime_surrogate_prediction": lime["surrogate_prediction"],
            "lime_abs_surrogate_error": abs(lime["surrogate_prediction"] - lime["model_prediction"]),
            "shap_base_value": shap_["base_value"], "shap_reconstructed": shap_["reconstructed"],
            "shap_abs_error": shap_["abs_error"],
            "top3_agreement": agree["top_k_agreement"], "directional_agreement": agree["directional_agreement"],
            "n_shared": len(agree["shared"]), "rank_correlation": agree["rank_correlation"],
            "lime_top3": ", ".join(agree["lime_top"]), "shap_top3": ", ".join(agree["shap_top"]),
        })
        details.append({
            "order": order, "test_index": int(idx),
            "inputs": {c: (None if pd.isna(v) else (v if isinstance(v, str) else float(v))) for c, v in x.iloc[0].items()},
            "lime_weights": dict(zip(D.FEATURES, lime["weights"].round(5).tolist())),
            "lime_conditions": lime["conditions"], "lime_intercept": lime["intercept"],
            "shap_values": dict(zip(D.FEATURES, shap_["values"].round(5).tolist())),
        })
        print(f"{order:2d} p={r['probability']:.3f} R2={lime['r2']:.3f} top3={agree['top_k_agreement']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(EXPERIMENTS / "explanation_eval.csv", index=False)
    (EXPERIMENTS / "explanation_details.json").write_text(json.dumps(details, indent=1))

    # Seed stability: five LIME seeds on the first sampled observation, and for contrast
    # on the observation with the lowest LIME fidelity.
    results = pd.DataFrame(rows)
    chosen = {"first sampled": 0, "lowest fidelity": int(results["lime_r2"].idxmin())}
    stability = []
    for label, order in chosen.items():
        obs = sample.iloc[order]
        x = obs[D.FEATURES].to_frame().T.astype(test[D.FEATURES].dtypes.to_dict())
        for seed in STABILITY_SEEDS:
            lime = E.explain_lime(pipe, lime_explainer, x, seed=seed)
            rank = np.argsort(-np.abs(lime["weights"]))
            for j, feature in enumerate(D.FEATURES):
                stability.append({"observation": label, "order": order, "seed": seed, "feature": feature,
                                  "condition": lime["conditions"][j], "weight": lime["weights"][j],
                                  "rank": int(np.where(rank == j)[0][0]) + 1,
                                  "r2": lime["r2"], "surrogate_prediction": lime["surrogate_prediction"]})
    pd.DataFrame(stability).to_csv(EXPERIMENTS / "seed_stability.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
