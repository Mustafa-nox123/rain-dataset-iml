"""LIME and SHAP explanations for the rain model, plus the agreement measures.

Both methods explain the same quantity: the model's raw score, which is the
log-odds of rain tomorrow. Both return one number per original input feature,
in the order data.FEATURES.
"""
from __future__ import annotations

import numpy as np
import scipy.stats
import shap
from lime.discretize import BaseDiscretizer
from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state

from data import CATEGORICAL, FEATURES

OUTPUT_SCALE = "log-odds (raw model score)"
MISSING = "not recorded"
MONTH_NAMES = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_IDX = FEATURES.index("Month")
# Chosen on validation-year rows (see src/tune_lime.py and experiments/lime_settings.csv).
LIME_KERNEL_WIDTH = 1.5
LIME_NUM_SAMPLES = 15000
LIME_SEED = 0


def exponential_kernel(d, kernel_width):
    """LIME's default proximity kernel, defined at module level so the explainer can be saved."""
    return np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------ matrices
def model_matrix(pipe, X):
    """DataFrame of raw inputs -> the 22-column numeric matrix the LightGBM model reads (NaN = missing)."""
    return np.asarray(pipe.named_steps["pre"].transform(X), dtype=float)


def category_levels(pipe) -> list[list[str]]:
    encoder = pipe.named_steps["pre"].named_transformers_["cat"]
    return [list(c) for c in encoder.categories_]


def to_lime(M, n_levels):
    """LIME cannot hold NaN in a categorical column, so a missing category gets its own code (= number of levels)."""
    L = np.array(M, dtype=float, copy=True)
    for j, n in enumerate(n_levels):
        L[np.isnan(L[..., j]), j] = n
    return L


def from_lime(L, n_levels):
    M = np.array(L, dtype=float, copy=True)
    for j, n in enumerate(n_levels):
        M[M[..., j] == n, j] = np.nan
    return M


def log_odds(pipe, M):
    return pipe.named_steps["model"].predict(M, raw_score=True)


# ------------------------------------------------------------ LIME with missing values
class MissingAwareQuartileDiscretizer(BaseDiscretizer):
    """Quartile bins for each numeric feature, plus one extra bin meaning 'not recorded'.

    LIME's own discretizer breaks on NaN. Here a missing value is a state of its
    own: perturbed samples are missing as often as the training data is, and
    they reach the model as NaN, which LightGBM handles natively.
    """

    def __init__(self, data, categorical_features, feature_names, random_state=None):
        self.to_discretize = [j for j in range(data.shape[1]) if j not in categorical_features]
        self.random_state = check_random_state(random_state)
        self.names, self.edges, self.means, self.stds, self.mins, self.maxs = {}, {}, {}, {}, {}, {}
        for j in self.to_discretize:
            col = data[:, j]
            col = col[~np.isnan(col)]
            qts = np.unique(np.percentile(col, [25, 50, 75]))
            name = feature_names[j]
            names = [f"{name} <= {qts[0]:.2f}"]
            names += [f"{qts[i]:.2f} < {name} <= {qts[i + 1]:.2f}" for i in range(len(qts) - 1)]
            names += [f"{name} > {qts[-1]:.2f}", f"{name} {MISSING}"]
            codes = np.searchsorted(qts, col)
            self.names[j], self.edges[j] = names, qts
            self.means[j] = [col[codes == b].mean() if (codes == b).any() else 0.0 for b in range(len(qts) + 1)]
            self.stds[j] = [col[codes == b].std() + 1e-11 if (codes == b).any() else 1e-11 for b in range(len(qts) + 1)]
            self.mins[j] = [col.min()] + qts.tolist()
            self.maxs[j] = qts.tolist() + [col.max()]
        # LIME only checks which features are discretized through the keys of `lambdas`.
        self.lambdas = {j: None for j in self.to_discretize}

    def bins(self, data, labels):  # required by the base class; not used
        return [self.edges[j] for j in self.to_discretize]

    def missing_code(self, j) -> int:
        return len(self.edges[j]) + 1

    def discretize(self, data):
        out = np.array(data, dtype=float, copy=True)
        for j in self.to_discretize:
            col = out[..., j]
            codes = np.searchsorted(self.edges[j], col).astype(float)
            out[..., j] = np.where(np.isnan(col), self.missing_code(j), codes)
        return out

    def undiscretize(self, data):
        """Turn bin codes back into values: a draw from within the bin, or NaN for the missing bin."""
        out = np.array(data, dtype=float, copy=True)
        for j in self.to_discretize:
            codes = np.atleast_1d(out[..., j]).astype(int)
            values = np.full(codes.shape, np.nan)
            present = codes != self.missing_code(j)
            c = codes[present]
            mean, std = np.array(self.means[j])[c], np.array(self.stds[j])[c]
            lo, hi = (np.array(self.mins[j])[c] - mean) / std, (np.array(self.maxs[j])[c] - mean) / std
            draw = lo.copy()
            ok = lo != hi
            draw[ok] = scipy.stats.truncnorm.rvs(lo[ok], hi[ok], loc=mean[ok], scale=std[ok],
                                                 random_state=self.random_state)
            values[present] = draw
            out[..., j] = values if out.ndim > 1 else values[0]
        return out


def build_lime_explainer(pipe, X_background, kernel_width: float = LIME_KERNEL_WIDTH) -> LimeTabularExplainer:
    """Fit LIME's sampling statistics on background rows (training data only)."""
    levels = category_levels(pipe)
    n_levels = [len(c) for c in levels]
    L = to_lime(model_matrix(pipe, X_background), n_levels)
    categorical = list(range(len(CATEGORICAL))) + [MONTH_IDX]
    names = {j: levels[j] + [MISSING] for j in range(len(CATEGORICAL))}
    names[MONTH_IDX] = MONTH_NAMES
    discretizer = MissingAwareQuartileDiscretizer(L, categorical, FEATURES, random_state=LIME_SEED)
    return LimeTabularExplainer(
        L, mode="regression", feature_names=FEATURES,
        categorical_features=categorical, categorical_names=names,
        discretizer=discretizer, kernel=exponential_kernel, kernel_width=kernel_width,
        feature_selection="none", random_state=LIME_SEED,
    )


def build_shap_explainer(pipe) -> shap.TreeExplainer:
    """Exact TreeSHAP on the fitted trees. Its output is on the raw-score (log-odds) scale."""
    return shap.TreeExplainer(pipe.named_steps["model"])


# ------------------------------------------------------------ explaining one observation
def explain_lime(pipe, explainer, x_row, seed: int = LIME_SEED, num_samples: int = LIME_NUM_SAMPLES) -> dict:
    n_levels = [len(c) for c in category_levels(pipe)]
    rng = check_random_state(seed)  # reseed everything so the same input gives the same explanation
    explainer.random_state = rng
    explainer.base.random_state = rng
    explainer.discretizer.random_state = rng
    row = to_lime(model_matrix(pipe, x_row), n_levels)[0]
    exp = explainer.explain_instance(
        row, lambda L: log_odds(pipe, from_lime(L, n_levels)),
        num_features=len(FEATURES), num_samples=num_samples,
    )
    weights = np.zeros(len(FEATURES))
    for j, w in exp.local_exp[1]:
        weights[j] = w
    return {
        "weights": weights,
        "conditions": list(exp.domain_mapper.discretized_feature_names),
        "r2": float(exp.score),
        "intercept": float(exp.intercept[1]),
        "surrogate_prediction": float(np.ravel(exp.local_pred)[0]),
        "model_prediction": float(exp.predicted_value),
    }


def explain_shap(pipe, explainer, x_row) -> dict:
    M = model_matrix(pipe, x_row)
    values = np.asarray(explainer.shap_values(M))
    values = values[-1] if values.ndim == 3 and values.shape[0] == 2 else values
    values = np.asarray(values).reshape(-1, len(FEATURES))[0]
    base = float(np.ravel(explainer.expected_value)[-1])
    output = float(log_odds(pipe, M)[0])
    reconstructed = base + float(values.sum())
    return {
        "values": values,
        "base_value": base,
        "reconstructed": reconstructed,
        "model_output": output,
        "abs_error": abs(reconstructed - output),
    }


def agreement(lime_weights, shap_values, k: int = 3) -> dict:
    """Top-k overlap between the two rankings, and how often shared features point the same way."""
    lime_top = [int(j) for j in np.argsort(-np.abs(lime_weights))[:k]]
    shap_top = [int(j) for j in np.argsort(-np.abs(shap_values))[:k]]
    shared = [j for j in lime_top if j in shap_top]
    same_sign = [j for j in shared if np.sign(lime_weights[j]) == np.sign(shap_values[j])]
    return {
        "lime_top": [FEATURES[j] for j in lime_top],
        "shap_top": [FEATURES[j] for j in shap_top],
        "shared": [FEATURES[j] for j in shared],
        "top_k_agreement": len(shared) / k,
        "directional_agreement": len(same_sign) / len(shared) if shared else None,
        "rank_correlation": float(scipy.stats.spearmanr(np.abs(lime_weights), np.abs(shap_values)).statistic),
    }


def explain(pipe, lime_explainer, shap_explainer, x_row, seed: int = LIME_SEED) -> dict:
    """Everything the app shows for one observation (a one-row DataFrame with the 22 features)."""
    lime_part = explain_lime(pipe, lime_explainer, x_row, seed=seed)
    shap_part = explain_shap(pipe, shap_explainer, x_row)
    return {
        "probability": float(sigmoid(shap_part["model_output"])),
        "log_odds": shap_part["model_output"],
        "output_scale": OUTPUT_SCALE,
        "lime": lime_part,
        "shap": shap_part,
        "agreement": agreement(lime_part["weights"], shap_part["values"]),
    }
