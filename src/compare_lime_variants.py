"""Compare forms of LIME on validation-year rows, to justify the one used.

Variants: quartile bins vs continuous features, each explaining log-odds or
probability. Uses 20 validation observations with no missing inputs, because
the continuous form cannot represent a missing reading. The test year is not used.

Run:  python src/compare_lime_variants.py
"""
from __future__ import annotations

import pathlib

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

import data as D
import explain as E

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    pipe = joblib.load(ROOT / "artifacts" / "model.joblib")
    train, val, _ = D.split_by_date(D.load_clean())
    X_train, _ = D.xy(train)
    X_val, _ = D.xy(val)
    rows = X_val[X_val.isna().sum(axis=1) == 0].sample(20, random_state=7)
    shap_explainer = E.build_shap_explainer(pipe)

    levels = E.category_levels(pipe)
    n_levels = [len(c) for c in levels]
    L = E.to_lime(E.model_matrix(pipe, X_train), n_levels)
    L_filled = np.where(np.isnan(L), np.nanmedian(L, axis=0), L)  # continuous LIME needs complete data
    categorical = list(range(len(D.CATEGORICAL))) + [E.MONTH_IDX]
    names = {j: levels[j] + [E.MISSING] for j in range(len(D.CATEGORICAL))}
    names[E.MONTH_IDX] = E.MONTH_NAMES
    common = dict(mode="regression", feature_names=D.FEATURES, categorical_features=categorical,
                  categorical_names=names, kernel=E.exponential_kernel, feature_selection="none", random_state=0)

    def binned():
        disc = E.MissingAwareQuartileDiscretizer(L, categorical, D.FEATURES, random_state=0)
        return LimeTabularExplainer(L, discretizer=disc, kernel_width=E.LIME_KERNEL_WIDTH, **common)

    def continuous():
        return LimeTabularExplainer(L_filled, discretize_continuous=False, **common)

    def to_log_odds(A):
        return E.log_odds(pipe, E.from_lime(A, n_levels))

    variants = {
        "quartile bins, log-odds (used)": (binned(), to_log_odds),
        "quartile bins, probability": (binned(), lambda A: E.sigmoid(to_log_odds(A))),
        "continuous, log-odds": (continuous(), to_log_odds),
        "continuous, probability": (continuous(), lambda A: E.sigmoid(to_log_odds(A))),
    }
    records = []
    for name, (explainer, fn) in variants.items():
        r2, top3 = [], []
        for i in range(len(rows)):
            x = rows.iloc[[i]]
            row = E.to_lime(E.model_matrix(pipe, x), n_levels)[0]
            exp = explainer.explain_instance(row, fn, num_features=len(D.FEATURES), num_samples=E.LIME_NUM_SAMPLES)
            weights = np.zeros(len(D.FEATURES))
            for j, w in exp.local_exp[1]:
                weights[j] = w
            shap_values = E.explain_shap(pipe, shap_explainer, x)["values"]
            r2.append(exp.score)
            top3.append(E.agreement(weights, shap_values)["top_k_agreement"])
        records.append({"variant": name, "r2_mean": np.mean(r2), "r2_min": np.min(r2), "r2_max": np.max(r2),
                        "top3_agreement_with_shap": np.mean(top3)})
        print(records[-1], flush=True)
    pd.DataFrame(records).round(4).to_csv(ROOT / "experiments" / "lime_variants.csv", index=False)


if __name__ == "__main__":
    main()
