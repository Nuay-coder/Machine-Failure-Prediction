"""Load the AI4I 2020 dataset and build model-ready features.

Source: Kaggle "Predictive Maintenance Dataset (AI4I 2020)" by Stephan Matzka
https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020
The data is synthetic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"

RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
}

# Failure-mode flags: they describe *how* a unit failed, so they leak the answer.
# Used only to build `failure_type`, never as model inputs.
MODE_LABELS = {
    "TWF": "Tool wear",
    "HDF": "Heat dissipation",
    "PWF": "Power",
    "OSF": "Overstrain",
    "RNF": "Random",
}
LEAKAGE_COLS = ["failure", "failure_type", *MODE_LABELS]

FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "power_w",
    "strain_minNm",
    "type_L",
    "type_M",
    "type_H",
]
TARGET = "failure"

# Plain-English names for the dashboard and SHAP chart.
FEATURE_LABELS = {
    "air_temp_k": "Air temperature (K)",
    "process_temp_k": "Process temperature (K)",
    "rpm": "Rotational speed (rpm)",
    "torque_nm": "Torque (Nm)",
    "tool_wear_min": "Tool wear (min)",
    "temp_diff_k": "Process − air temperature gap (K)",
    "power_w": "Mechanical power (W)",
    "strain_minNm": "Tool wear × torque (strain)",
    "type_L": "Product type L (low quality)",
    "type_M": "Product type M (medium quality)",
    "type_H": "Product type H (high quality)",
}


KAGGLE_URL = "https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020"


class DataNotFoundError(FileNotFoundError):
    """The dataset CSV has not been downloaded yet."""


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not Path(path).is_file():
        raise DataNotFoundError(
            f"Dataset not found at {path}\n"
            f"Download it from {KAGGLE_URL}\n"
            f"and save the CSV as data/raw/ai4i2020.csv"
        )
    return pd.read_csv(path, encoding="utf-8-sig").rename(columns=RENAME)


def label_failure_type(df: pd.DataFrame) -> pd.Series:
    """One label per unit.

    Rules (documented data-quality choices):
    - `failure` is the ground truth. Units with failure = 0 are "No failure",
      including the 18 rows that carry an RNF flag without a recorded failure.
    - Failed units with no mode flag (9 rows) are "Unknown".
    - Failed units with more than one mode flag (24 rows) are "Multiple".
    """
    flags = df[list(MODE_LABELS)]
    n_modes = flags.sum(axis=1)
    single = flags.idxmax(axis=1).map(MODE_LABELS)
    out = np.select(
        [df[TARGET] == 0, n_modes == 0, n_modes > 1],
        ["No failure", "Unknown", "Multiple"],
        default=single,
    )
    return pd.Series(out, index=df.index, name="failure_type")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
    df["power_w"] = df["torque_nm"] * df["rpm"] * 2 * np.pi / 60
    df["strain_minNm"] = df["tool_wear_min"] * df["torque_nm"]
    for t in ("L", "M", "H"):
        df[f"type_{t}"] = (df["type"] == t).astype(int)
    df["failure_type"] = label_failure_type(df)
    return df


def load_dataset(path: Path = RAW_PATH) -> pd.DataFrame:
    df = add_features(load_raw(path))
    assert not set(FEATURES) & set(LEAKAGE_COLS), "leakage column in FEATURES"
    return df


if __name__ == "__main__":
    import sys

    pd.set_option("display.width", 200)
    try:
        df = load_dataset()
    except DataNotFoundError as e:
        sys.exit(f"Error: {e}")
    print("shape:", df.shape)
    new = ["temp_diff_k", "power_w", "strain_minNm"]
    print("\nEngineered features:")
    print(df[new].describe().T[["min", "mean", "50%", "max"]].round(1).to_string())
    print("\nFailure rate by engineered-feature quartile:")
    for c in new:
        q = pd.qcut(df[c], 4)
        print(f"  {c}:", (df.groupby(q, observed=True)[TARGET].mean() * 100).round(2).tolist())
    print("\nfailure_type counts:")
    print(df["failure_type"].value_counts().to_string())
    print("\nfailures total:", int(df[TARGET].sum()))
