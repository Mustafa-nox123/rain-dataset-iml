"""Preprocessing recipes, built as scikit-learn transformers.

They are always used inside a Pipeline with the model, so anything they learn
(medians, scaling, category lists) comes only from the rows the model is fitted on.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from data import CATEGORICAL, NUMERIC

SKEWED = ["Rainfall", "Evaporation"]
PLAIN_NUMERIC = [c for c in NUMERIC if c not in SKEWED + ["Month"]]


def linear_preprocessor() -> ColumnTransformer:
    """For logistic regression and the MLP: complete, scaled, one-hot input."""
    impute_scale = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]
    numeric = Pipeline(impute_scale)
    skewed = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] + impute_scale)
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, PLAIN_NUMERIC),
        ("skew", skewed, SKEWED),
        ("cat", categorical, CATEGORICAL),
        # Month as a category: seasonality is not a straight-line effect.
        ("month", OneHotEncoder(handle_unknown="ignore"), ["Month"]),
    ])


def tree_preprocessor() -> ColumnTransformer:
    """For tree models: categories become integer codes, numbers pass through.

    Output keeps one column per original feature, in the order CATEGORICAL + NUMERIC.
    Missing or unseen categories become NaN, which the tree models handle natively.
    """
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan
    )
    return ColumnTransformer([
        ("cat", encoder, CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ], verbose_feature_names_out=False)


# Positions of the categorical columns in the tree preprocessor's output.
TREE_CATEGORICAL_IDX = list(range(len(CATEGORICAL)))
