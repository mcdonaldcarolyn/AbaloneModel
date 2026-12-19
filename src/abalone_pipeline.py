"""
abalone_pipeline.py
-------------------
Reusable building blocks for the abalone age project.

Everything that changes the data lives here as a scikit-learn transformer, so the
exact same steps run inside cross-validation, on the held-out test set, and on any
new abalone measured in the field.

Contents
- COLUMN constants: raw column names and the lab / field feature sets
- load_abalone(): loads the UCI data (online via ucimlrepo, or the local copy)
- add_age_class(): builds the three-class target (juvenile / prime / older)
- QualityFixer: turns physically impossible measurements into NaN
- FeatureEngineer: adds size and weight ratios, then keeps only the chosen feature set
- build_preprocessor(): ColumnTransformer for imputation, transformation, scaling, encoding
- make_pipeline_for(): QualityFixer -> FeatureEngineer -> preprocessor -> model
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------
RAW_COLUMNS = [
    "Sex", "Length", "Diameter", "Height", "Whole_weight",
    "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings",
]
SIZE_COLS = ["Length", "Diameter", "Height"]                         # mm
WEIGHT_COLS = ["Whole_weight", "Shucked_weight", "Viscera_weight", "Shell_weight"]  # g
PART_WEIGHTS = ["Shucked_weight", "Viscera_weight", "Shell_weight"]  # parts of the whole

# Measurements that can be taken on a LIVE abalone and then returned to the reef.
# (My classification, based on how each measurement is taken; UCI does not label this.)
FIELD_RAW = ["Length", "Diameter", "Height", "Whole_weight"]
# Lab model: everything, including measurements that require killing the animal.
LAB_RAW = ["Sex"] + SIZE_COLS + WEIGHT_COLS

# UCI divided every continuous value by 200 for neural-network use.
UCI_SCALE = 200

AGE_CLASSES = ["juvenile", "prime", "older"]   # 1-8 rings, 9-10 rings, 11+ rings


# ---------------------------------------------------------------------------
# Loading and target
# ---------------------------------------------------------------------------
def load_abalone(local_path="data/abalone.data", restore_units=True):
    """Load the UCI Abalone data.

    Tries the official UCI repository first (ucimlrepo, id=1). If there is no
    internet connection, falls back to the local copy in data/abalone.data,
    which is an unmodified copy of the UCI file.

    restore_units=True multiplies continuous columns by 200 so lengths are in mm
    and weights in grams again.
    """
    try:
        from ucimlrepo import fetch_ucirepo
        uci = fetch_ucirepo(id=1)
        df = pd.concat([uci.data.features, uci.data.targets], axis=1)
        source = "UCI repository (ucimlrepo, id=1)"
    except Exception:  # no internet or package missing
        df = pd.read_csv(Path(local_path), header=None, names=RAW_COLUMNS)
        source = f"local copy: {local_path}"

    df = df[RAW_COLUMNS].copy()
    if restore_units:
        cont = SIZE_COLS + WEIGHT_COLS
        df[cont] = df[cont] * UCI_SCALE
    df["Age_years"] = df["Rings"] + 1.5        # UCI: rings + 1.5 = age in years
    print(f"Loaded {len(df):,} abalone from {source}")
    return df


def add_age_class(df, bins=(0, 8, 10, np.inf), labels=AGE_CLASSES):
    """Three age classes, grouped as in Clark, Schreter & Adams (1996):
    juvenile = 1-8 rings, prime = 9-10 rings, older = 11+ rings."""
    out = df.copy()
    out["Age_class"] = pd.cut(out["Rings"], bins=bins, labels=labels).astype(str)
    return out


# ---------------------------------------------------------------------------
# Custom transformers
# ---------------------------------------------------------------------------
class QualityFixer(BaseEstimator, TransformerMixin):
    """Recode physically impossible measurements as missing (NaN).

    Rules (each found during data profiling):
    1. Height of 0 mm is impossible for a living abalone.
    2. Height more than `max_height_ratio` x Length is a recording error
       (typical ratio is about 0.26; two records are 0.73 and 2.48).
    3. A body part (shucked, viscera or shell weight) cannot weigh more than
       the whole animal.

    The NaNs are filled later by the imputer, inside the Pipeline, so the
    imputation values are learned only from training folds (no leakage).
    """

    def __init__(self, max_height_ratio=0.7):
        self.max_height_ratio = max_height_ratio

    def fit(self, X, y=None):
        return self  # nothing to learn: the rules are fixed

    def transform(self, X):
        X = X.copy()
        if "Height" in X:
            bad_height = (X["Height"] <= 0)
            if "Length" in X:
                bad_height |= (X["Height"] > self.max_height_ratio * X["Length"])
            X.loc[bad_height, "Height"] = np.nan
        if "Whole_weight" in X:
            for part in PART_WEIGHTS:
                if part in X:
                    X.loc[X[part] > X["Whole_weight"], part] = np.nan
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add engineered ratios, then keep only the chosen feature set.

    feature_set="lab"   -> all raw measurements + all ratios (incl. lethal ones)
    feature_set="field" -> only non-lethal measurements + ratios built from them
    include_sex         -> add Sex to the field set (Sex usually needs a gonad
                           check, so it is optional for the field model)

    Engineered features
    - volume       = Length x Diameter x Height   (shell volume proxy, mm^3)
    - density      = Whole_weight / volume        (older shells are thicker)
    - shape        = Height / Length              (how domed the shell is)
    - meat_yield   = Shucked_weight / Whole_weight   (lab only)
    - shell_ratio  = Shell_weight / Whole_weight     (lab only)
    - viscera_ratio= Viscera_weight / Whole_weight   (lab only)
    """

    FIELD_ENGINEERED = ["volume", "density", "shape"]
    LAB_ENGINEERED = FIELD_ENGINEERED + ["meat_yield", "shell_ratio", "viscera_ratio"]

    def __init__(self, feature_set="lab", include_sex=False, add_ratios=True):
        self.feature_set = feature_set
        self.include_sex = include_sex
        self.add_ratios = add_ratios

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.add_ratios:
            X["volume"] = X["Length"] * X["Diameter"] * X["Height"]
            X["density"] = X["Whole_weight"] / X["volume"]
            X["shape"] = X["Height"] / X["Length"]
            if self.feature_set == "lab":
                X["meat_yield"] = X["Shucked_weight"] / X["Whole_weight"]
                X["shell_ratio"] = X["Shell_weight"] / X["Whole_weight"]
                X["viscera_ratio"] = X["Viscera_weight"] / X["Whole_weight"]
            X = X.replace([np.inf, -np.inf], np.nan)

        if self.feature_set == "lab":
            keep = LAB_RAW + (self.LAB_ENGINEERED if self.add_ratios else [])
        elif self.feature_set == "field":
            keep = FIELD_RAW + (self.FIELD_ENGINEERED if self.add_ratios else [])
            if self.include_sex:
                keep = ["Sex"] + keep
        else:
            raise ValueError("feature_set must be 'lab' or 'field'")
        return X[keep]


# ---------------------------------------------------------------------------
# Preprocessing and full pipeline
# ---------------------------------------------------------------------------
def build_preprocessor():
    """Numeric columns: median imputation -> Yeo-Johnson power transform
    (also standardizes). Categorical (Sex): one-hot encoding.
    Columns are picked by dtype, so the same preprocessor works for the
    lab set (with Sex) and the field set (without Sex)."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ], verbose_feature_names_out=False)


def make_pipeline_for(model, feature_set="lab", include_sex=False, add_ratios=True):
    """Full, leak-free pipeline: clean -> engineer -> preprocess -> model."""
    return Pipeline([
        ("quality", QualityFixer()),
        ("features", FeatureEngineer(feature_set=feature_set,
                                     include_sex=include_sex,
                                     add_ratios=add_ratios)),
        ("prep", build_preprocessor()),
        ("model", model),
    ])
