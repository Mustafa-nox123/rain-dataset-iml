"""Tune, compare and save the models.

Protocol
1. Tune: every candidate setting is fitted on the training years and scored on
   the validation year. All trials are written to experiments/tuning_results.csv.
2. Select: for each model keep the setting with the best validation ROC AUC, and
   choose its decision threshold (best F1) on the same validation predictions.
3. Final: refit that setting on train + validation and score once on the test year.

Run:  python src/train.py
"""
from __future__ import annotations

import json
import pathlib
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score, log_loss,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

import data as D
from preprocess import TREE_CATEGORICAL_IDX, linear_preprocessor, tree_preprocessor

SEED = 42
ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
ARTIFACTS = ROOT / "artifacts"
LGBM_MAX_TREES = 3000
LGBM_PATIENCE = 100


# ---------------------------------------------------------------- metrics
def score(y, p, threshold: float = 0.5) -> dict:
    """Threshold-free metrics plus accuracy / precision / recall / F1 at one threshold."""
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }


def best_f1_threshold(y, p) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


# ---------------------------------------------------------------- search spaces
def search_space() -> dict[str, list[dict]]:
    """The candidate settings for each model. Fixed seed, so the list is reproducible."""
    return {
        "logreg": list(ParameterGrid({"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]})),
        "random_forest": list(ParameterSampler({
            "max_depth": [10, 14, 18, 24, None],
            "min_samples_leaf": [1, 3, 5, 10, 20],
            "max_features": ["sqrt", 0.3, 0.5],
            "max_samples": [0.5, 0.8, None],
        }, n_iter=12, random_state=SEED)),
        "lightgbm": list(ParameterSampler({
            "learning_rate": [0.02, 0.03, 0.05, 0.1],
            "num_leaves": [15, 31, 63, 127],
            "min_child_samples": [20, 50, 100, 200, 400],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.5, 0.7, 0.9],
            "reg_lambda": [0.0, 1.0, 5.0, 20.0],
        }, n_iter=30, random_state=SEED)),
        "mlp": list(ParameterSampler({
            "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
            "alpha": [1e-4, 1e-3, 1e-2],
            "learning_rate_init": [1e-3, 3e-3],
        }, n_iter=10, random_state=SEED)),
    }


def build(name: str, params: dict) -> Pipeline:
    """Preprocessing + model in one Pipeline, so nothing is learned outside the fit."""
    if name == "logreg":
        return Pipeline([("pre", linear_preprocessor()),
                         ("model", LogisticRegression(max_iter=3000, **params))])
    if name == "mlp":
        # early_stopping holds out 10% of the *fitting* rows to decide when to stop.
        return Pipeline([("pre", linear_preprocessor()),
                         ("model", MLPClassifier(batch_size=256, early_stopping=True, n_iter_no_change=10,
                                                 max_iter=200, random_state=SEED, **params))])
    if name == "random_forest":
        return Pipeline([("pre", tree_preprocessor()),
                         ("model", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, **params))])
    if name == "lightgbm":
        return Pipeline([("pre", tree_preprocessor()),
                         ("model", lgb.LGBMClassifier(subsample_freq=1, random_state=SEED, n_jobs=-1,
                                                      verbose=-1, **params))])
    raise ValueError(name)


def fit(name: str, params: dict, X, y, eval_set=None) -> tuple[Pipeline, dict]:
    """Fit one pipeline. For LightGBM with an eval_set, the number of trees is set by early stopping."""
    extra = {}
    if name != "lightgbm":
        return build(name, params).fit(X, y), extra
    if eval_set is None:
        pipe = build(name, params)
        pipe.fit(X, y, model__categorical_feature=TREE_CATEGORICAL_IDX)
        return pipe, extra
    pipe = build(name, {**params, "n_estimators": LGBM_MAX_TREES})
    pre = pipe.named_steps["pre"].fit(X)
    X_eval, y_eval = eval_set
    pipe.named_steps["model"].fit(
        pre.transform(X), y,
        eval_X=(pre.transform(X_eval),), eval_y=(y_eval,), eval_metric="auc",
        categorical_feature=TREE_CATEGORICAL_IDX,
        callbacks=[lgb.early_stopping(LGBM_PATIENCE, verbose=False)],
    )
    extra["n_estimators"] = int(pipe.named_steps["model"].best_iteration_)
    return pipe, extra


def proba(pipe: Pipeline, X) -> np.ndarray:
    return pipe.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- main
def main() -> None:
    EXPERIMENTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    train, val, test = D.split_by_date(D.load_clean())
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = D.xy(train), D.xy(val), D.xy(test)
    trainval = pd.concat([train, val])
    X_tv, y_tv = D.xy(trainval)

    # 1. Tune on the validation year
    trials, best = [], {}
    for name, candidates in search_space().items():
        for i, params in enumerate(candidates):
            start = time.time()
            pipe, extra = fit(name, params, X_tr, y_tr, eval_set=(X_va, y_va))
            p_va = proba(pipe, X_va)
            row = {"model": name, "trial": i, "params": json.dumps({**params, **extra}, default=str),
                   **{f"val_{k}": v for k, v in score(y_va, p_va).items()},
                   "fit_seconds": round(time.time() - start, 1)}
            trials.append(row)
            print(f"{name:14s} {i:2d} val_auc={row['val_roc_auc']:.4f} {row['fit_seconds']:6.1f}s {row['params']}", flush=True)
            if name not in best or row["val_roc_auc"] > best[name]["val"]["roc_auc"]:
                best[name] = {"params": {**params, **extra}, "val": score(y_va, p_va),
                              "threshold": best_f1_threshold(y_va, p_va)}
        pd.DataFrame(trials).to_csv(EXPERIMENTS / "tuning_results.csv", index=False)

    # 2 + 3. Refit each model's best setting on train + validation, score once on test
    results, test_pred, fitted = {}, pd.DataFrame({"y_true": y_te.values}), {}
    prior = DummyClassifier(strategy="prior").fit(X_tv, y_tv)
    results["always_base_rate"] = {"test": score(y_te, prior.predict_proba(X_te)[:, 1])}
    for name, info in best.items():
        pipe, _ = fit(name, info["params"], X_tv, y_tv)
        p_te = proba(pipe, X_te)
        test_pred[name] = p_te
        fitted[name] = pipe
        results[name] = {
            "best_params": info["params"],
            "validation": info["val"],
            "threshold": info["threshold"],
            "test": score(y_te, p_te),
            "test_at_threshold": score(y_te, p_te, info["threshold"]),
        }
        print(f"FINAL {name:14s} test_auc={results[name]['test']['roc_auc']:.4f}", flush=True)

    black_boxes = [m for m in best if m != "logreg"]
    selected = max(black_boxes, key=lambda m: best[m]["val"]["roc_auc"])
    results["selected_model"] = selected
    (EXPERIMENTS / "final_results.json").write_text(json.dumps(results, indent=2, default=str))
    test_pred.to_csv(EXPERIMENTS / "test_predictions.csv", index=False)

    joblib.dump(fitted[selected], ARTIFACTS / "model.joblib", compress=3)
    joblib.dump(fitted["logreg"], ARTIFACTS / "baseline_logreg.joblib", compress=3)
    print("selected:", selected)


if __name__ == "__main__":
    main()
