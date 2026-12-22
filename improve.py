"""Step 2: try to beat the chosen model. Development patients only; same folds throughout."""
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from cardiosure.data import (BINARY, CATEGORICAL, COLS, FEATURES, NUMERIC, ROOT, SEED,
                             add_features, clean, load_raw, split)
from cardiosure.models import pipe

warnings.filterwarnings("ignore")
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
LR = lambda C=0.1: LogisticRegression(C=C, max_iter=5000)
XGB = lambda: XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.02, subsample=0.8,
                            colsample_bytree=0.7, reg_lambda=10, random_state=SEED, n_jobs=1)


def with_cols(num, cat, model, flags=False):
    return Pipeline([("prep", ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=flags), StandardScaler()), num),
        ("bin", SimpleImputer(strategy="most_frequent", add_indicator=flags), BINARY),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent", add_indicator=flags),
                              OneHotEncoder(handle_unknown="ignore")), cat)])), ("model", model)])


def evaluate(name, est, d, log, loho=True):
    X, y = d, d["y"]
    s = cross_val_score(est, X, y, cv=CV, scoring="roc_auc", n_jobs=2)
    row = {"experiment": name, "patients": len(d), "cv_auc": s.mean(), "se": s.std(ddof=1) / len(s) ** .5}
    if loho:
        new = cross_val_score(est, X, y, groups=d["site"], cv=LeaveOneGroupOut(), scoring="roc_auc")
        row["new_hospital_auc"] = new.mean()
    log.append(row)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    raw = load_raw()
    dev, _ = split(clean(raw))
    log = []
    evaluate("chosen: logistic, 11 inputs", pipe(LR()), dev, log)
    evaluate("+ pairwise interactions", Pipeline([("prep", pipe(LR()).named_steps["prep"]),
             ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
             ("model", LR(0.003))]), dev, log)
    evaluate("ensemble: logistic + xgboost + svm", VotingClassifier(
        [("lr", pipe(LR())), ("xgb", pipe(XGB())), ("svm", pipe(SVC(C=0.5, gamma=0.03, probability=True, random_state=SEED)))],
        voting="soft"), dev, log)
    evaluate("+ slope, ca, thal (filled in)", with_cols(NUMERIC + ["ca"], CATEGORICAL + ["slope", "thal"], LR()), dev, log)
    # The trap: the same data without cleaning zeros, plus 'was it missing?' flags.
    trap = dev.copy()
    orig = raw.drop_duplicates()
    key = clean(raw)
    zero = orig["chol"].to_numpy() == 0
    keyed = key.assign(zero=zero)
    d2, _ = split(keyed)
    assert (d2["age"].values == dev["age"].values).all()
    trap.loc[d2["zero"].values, "chol"] = 0
    evaluate("TRAP: chol=0 kept + missing flags, xgboost",
             with_cols(NUMERIC + ["ca"], CATEGORICAL + ["slope", "thal"], XGB(), flags=True), trap, log)
    evaluate("same xgboost, cleaned data", pipe(XGB()), dev, log)
    cle = dev[dev.site == "cleveland"]
    evaluate("Cleveland only, 11 inputs", pipe(LR()), cle, log, loho=False)
    evaluate("Cleveland only, + scan results (ca, thal, slope)",
             with_cols(NUMERIC + ["ca"], CATEGORICAL + ["slope", "thal"], LR()), cle, log, loho=False)
    pd.DataFrame(log).to_csv(ROOT / "reports" / "experiments.csv", index=False)
