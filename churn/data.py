"""Load the customer records and pick the columns the model may use."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "customer_churn.csv"

TARGET = "exited"
COUNTRIES = ["France", "Germany", "Spain"]
NUMERIC = ["age", "balance", "numofproducts", "isactivemember"]

# Columns that reveal the answer. "complain" equals "exited" in 9,986 of the
# 10,000 rows. The satisfaction score may be recorded after a complaint.
LEAKS = ["complain", "satisfaction_score"]

# Column names of the matrix the trees are trained on, in order.
FEATURES = NUMERIC + [f"geography={country}" for country in COUNTRIES]


def load(path=DATA_FILE):
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    return df


def to_matrix(df):
    """Turn customer records into the numeric matrix described by FEATURES."""
    unknown = set(df["geography"]) - set(COUNTRIES)
    if unknown:
        raise ValueError(f"unknown geography: {sorted(unknown)}")
    X = df[NUMERIC].astype(float)
    for country in COUNTRIES:
        X[f"geography={country}"] = (df["geography"] == country).astype(float)
    return X[FEATURES].to_numpy()
