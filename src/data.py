"""Load the Rain in Australia data and split it by date.

Every script and notebook imports from here so the cleaning rules and the
train / validation / test boundaries are defined exactly once.
"""
from __future__ import annotations

import pathlib

import pandas as pd

RAW_PATH = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "weatherAUS.csv"

TARGET = "RainTomorrow"

# RISK_MM is the rainfall measured on the *next* day. RainTomorrow is simply
# "RISK_MM > 1", so keeping it would hand the model the answer.
LEAKY_COLUMNS = ["RISK_MM"]

CATEGORICAL = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]
NUMERIC = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm", "Month",
]
FEATURES = CATEGORICAL + NUMERIC  # 22 inputs

# Validation and test are each one full year, so each covers every season once.
VAL_START = pd.Timestamp("2015-07-01")
TEST_START = pd.Timestamp("2016-07-01")


def load_clean(path: pathlib.Path = RAW_PATH) -> pd.DataFrame:
    """Return the cleaned table: Date, the 22 features, and a 0/1 target.

    Only row-independent steps happen here (dropping columns, deriving Month,
    recoding the target). Anything that learns from the data, such as imputing
    missing values or scaling, is left to the model pipeline so it can be
    fitted on the training split alone.
    """
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.drop(columns=LEAKY_COLUMNS)
    df = df.dropna(subset=[TARGET])
    df["Month"] = df["Date"].dt.month
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    df = df.sort_values(["Date", "Location"]).reset_index(drop=True)
    return df[["Date"] + FEATURES + [TARGET]]


def split_by_date(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train (before Jul 2015), validation (Jul 2015 - Jun 2016), test (from Jul 2016)."""
    train = df[df["Date"] < VAL_START]
    val = df[(df["Date"] >= VAL_START) & (df["Date"] < TEST_START)]
    test = df[df["Date"] >= TEST_START]
    return train, val, test


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the feature columns from the target."""
    return df[FEATURES], df[TARGET]


if __name__ == "__main__":
    data = load_clean()
    for name, part in zip(["train", "val", "test"], split_by_date(data)):
        print(
            f"{name:5s} rows={len(part):6d}  {part['Date'].min().date()} to {part['Date'].max().date()}"
            f"  rain rate={part[TARGET].mean():.3f}"
        )
