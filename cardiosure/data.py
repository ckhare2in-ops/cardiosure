"""Load and clean the four-hospital UCI heart disease data, and make the locked split."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SITES = ["cleveland", "hungarian", "switzerland", "va"]
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]

# slope, ca and thal are left out: they are 34%, 66% and 53% missing overall, and
# whether they are missing mostly tells you the hospital, not the patient's health.
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "hr_pct"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
SEED = 42


def load_raw() -> pd.DataFrame:
    frames = []
    for site in SITES:
        df = pd.read_csv(RAW / f"processed.{site}.data", header=None, names=COLS, na_values="?")
        frames.append(df.astype(float).assign(site=site))
    return pd.concat(frames, ignore_index=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Share of the age-predicted maximum heart rate reached in the exercise test.
    df["hr_pct"] = df["thalach"] / (220 - df["age"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    # A cholesterol or blood pressure of 0 is impossible: it is a missing value in disguise.
    df.loc[df["chol"] == 0, "chol"] = np.nan
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan
    df["y"] = (df["num"] > 0).astype(int)  # >50% narrowing of a major vessel on angiography
    return add_features(df).reset_index(drop=True)


def split(df: pd.DataFrame):
    """80% development, 20% locked test, balanced by hospital and diagnosis."""
    strata = df["site"] + "_" + df["y"].astype(str)
    dev, test = train_test_split(df, test_size=0.2, stratify=strata, random_state=SEED)
    return dev.reset_index(drop=True), test.reset_index(drop=True)
