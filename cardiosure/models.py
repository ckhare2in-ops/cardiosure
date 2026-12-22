"""Candidate models, ordered from simplest to most complex, with their tuning grids."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .data import BINARY, CATEGORICAL, NUMERIC, SEED


def preprocess(spline=False):
    num = [SimpleImputer(strategy="median"), StandardScaler()]
    if spline:
        num.append(SplineTransformer(n_knots=4, degree=3, include_bias=False))
    return ColumnTransformer([
        ("num", make_pipeline(*num), NUMERIC),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])


def pipe(model, spline=False):
    return Pipeline([("prep", preprocess(spline)), ("model", model)])


def candidates():
    C = np.logspace(-3, 1, 7)
    return {
        "baseline_guess": (pipe(DummyClassifier()), {}),
        "logistic": (pipe(LogisticRegression(max_iter=5000)), {"model__C": C}),
        "logistic_spline": (pipe(LogisticRegression(max_iter=5000), spline=True), {"model__C": C}),
        "svm_rbf": (pipe(SVC(random_state=SEED)),
                    {"model__C": [0.1, 0.5, 2], "model__gamma": [0.01, 0.03, 0.1]}),
        "random_forest": (pipe(RandomForestClassifier(200, random_state=SEED)),
                          {"model__min_samples_leaf": [3, 8, 20], "model__max_features": [0.3, "sqrt"]}),
        "xgboost": (pipe(XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.7,
                                       random_state=SEED, n_jobs=1)),
                    {"model__max_depth": [1, 2, 4], "model__learning_rate": [0.02, 0.06],
                     "model__reg_lambda": [10]}),
        "lightgbm": (pipe(LGBMClassifier(n_estimators=150, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.7, random_state=SEED, verbose=-1, n_jobs=1)),
                     {"model__num_leaves": [3, 7], "model__learning_rate": [0.02, 0.06],
                      "model__min_child_samples": [30]}),
        "neural_net": (pipe(MLPClassifier(early_stopping=True, max_iter=1000, random_state=SEED)),
                       {"model__hidden_layer_sizes": [(8,), (32,)], "model__alpha": [0.1, 3]}),
        "overfit_demo": (pipe(XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.3,
                                            reg_lambda=0, random_state=SEED, n_jobs=1)), {}),
    }
