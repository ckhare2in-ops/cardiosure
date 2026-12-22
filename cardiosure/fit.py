"""Fit the whole bundle: stage 1, stage 2 and the donor results used to suggest tests."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .data import BINARY, CATEGORICAL, FEATURES, NUMERIC, SEED
from .models import pipe
from .predict import REQUIRED, ROUTINE, SCANS, contributions

THAL = (3, 6, 7)
STAGE2_C = 0.3         # chosen by cross-validation on Cleveland development patients
LOW_AFTER_SCAN = 0.15  # the stage 1 cut-off of 0.26 let too many diseased patients through after a scan


def export_stage1(model, low, high, X):
    """Plain-JSON copy of the model so the web page computes exactly the same probability."""
    prep, lr = model.named_steps["prep"], model.named_steps["model"]
    n, b, c = (prep.named_transformers_[k] for k in ("num", "bin", "cat"))
    k = iter(lr.coef_[0])
    out = {"intercept": float(lr.intercept_[0]), "low": low, "high": high, "numeric": {}, "binary": {}, "categorical": {}}
    for i, f in enumerate(NUMERIC):
        out["numeric"][f] = {"median": float(n[0].statistics_[i]), "mean": float(n[1].mean_[i]),
                             "scale": float(n[1].scale_[i]), "coef": float(next(k))}
    for i, f in enumerate(BINARY):
        out["binary"][f] = {"mode": float(b.statistics_[i]), "coef": float(next(k))}
    for i, f in enumerate(CATEGORICAL):
        out["categorical"][f] = {"mode": float(c[0].statistics_[i]),
                                 "coef": {str(int(v)): float(next(k)) for v in c[1].categories_[i]}}
    # Average contribution of each input, so an explanation reads "compared with the average patient".
    out["base"] = pd.DataFrame([contributions(out, r) for r in X.to_dict("records")]).mean().round(12).to_dict()
    return out


def scan_matrix(d, z, tests):
    cols = [z]
    if "ca" in tests:
        cols.append(d["ca"].to_numpy())
    if "thal" in tests:
        cols += [(d["thal"] == t).to_numpy(float) for t in THAL]
    return np.column_stack(cols)


def fit_stage2(dev, z, C=STAGE2_C):
    """One small model per combination of scans, so either scan can be used alone.

    Only Cleveland recorded these scans for nearly everyone. z is the out-of-fold stage 1 score.
    """
    keep = ((dev["site"] == "cleveland") & dev[list(SCANS)].notna().all(axis=1)).to_numpy()
    d, zc = dev[keep], z[keep]
    out = {}
    for tests in (("ca",), ("thal",), ("ca", "thal")):
        lr = LogisticRegression(C=C, max_iter=5000).fit(scan_matrix(d, zc, tests), d["y"])
        w = iter(lr.coef_[0])
        s = {"intercept": float(lr.intercept_[0]), "z": float(next(w)), "base": {}}
        if "ca" in tests:
            s["ca"] = float(next(w))
            s["base"]["ca"] = s["ca"] * float(d["ca"].mean())
        if "thal" in tests:
            s["thal"] = {str(t): float(next(w)) for t in THAL}
            s["base"]["thal"] = float(d["thal"].map(lambda v: s["thal"][str(int(v))]).mean())
        out["+".join(tests)] = s
    return out


def fit_bundle(dev, C, low, high):
    X, y = dev[FEATURES], dev["y"]
    model = pipe(LogisticRegression(C=C, max_iter=5000)).fit(X, y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    z = cross_val_predict(model, X, y, cv=cv, method="decision_function")
    out = export_stage1(model, low, high, X)
    out["low_after_scan"] = LOW_AFTER_SCAN
    out["stage2"] = fit_stage2(dev, z)
    d = dev.assign(p=np.round(1 / (1 + np.exp(-z)), 1))
    d["chol"], d["trestbps"], d["thalach"] = d["chol"].round(-1), d["trestbps"].round(-1), d["thalach"].round(-1)
    d["oldpeak"] = (d["oldpeak"] * 2).round() / 2
    out["donors"] = {}
    for k in [k for k in ROUTINE if k not in REQUIRED]:
        g = d.dropna(subset=[k]).groupby(["p", k]).size()
        out["donors"][k] = [[float(a), float(b), int(n)] for (a, b), n in g.items()]
    g = d[d["site"] == "cleveland"].dropna(subset=list(SCANS)).groupby(["p", *SCANS]).size()
    out["donors"]["scans"] = [[float(p), float(ca), float(th), int(n)] for (p, ca, th), n in g.items()]
    return model, out
