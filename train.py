"""Step 3: tune, set decision zones on development patients, then open the locked test once."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from cardiosure.data import FEATURES, ROOT, SEED, clean, load_raw, split
from cardiosure.models import pipe
from cardiosure.fit import fit_bundle

MIN_SENSITIVITY = 0.95  # "unlikely" may miss at most about 5% of diseased patients
MIN_PRECISION = 0.90    # "likely" must be right at least about 90% of the time


def zones(p, y):
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    low = max(t for t in grid if (p[y == 1] >= t).mean() >= MIN_SENSITIVITY)
    high = min(t for t in grid if t > low and (p >= t).any() and y[p >= t].mean() >= MIN_PRECISION)
    return float(low), float(high)


def summary(p, y, low, high):
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, p >= 0.5).ravel())
    sure = (p < low) | (p >= high)
    return {"patients": len(y), "auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "accuracy": (tp + tn) / len(y), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "answered": sure.mean(), "accuracy_when_answered": ((p >= high) == y)[sure].mean(),
            "unlikely_n": int((p < low).sum()), "unlikely_diseased": int(y[p < low].sum()),
            "likely_n": int((p >= high).sum()), "likely_healthy": int((1 - y[p >= high]).sum()),
            "mean_predicted": p.mean(), "actual_rate": y.mean()}


def boot(p, y, low, high, n=2000):
    rng, out = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            out.append(summary(p[i], y[i], low, high))
    d = pd.DataFrame(out)[["auc", "accuracy", "sensitivity", "specificity", "accuracy_when_answered"]]
    return {c: [float(d[c].quantile(.025)), float(d[c].quantile(.975))] for c in d}


if __name__ == "__main__":
    dev, test = split(clean(load_raw()))
    X, y = dev[FEATURES], dev["y"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe(LogisticRegression(max_iter=5000)), {"model__C": np.logspace(-3, 1, 13)},
                          scoring="neg_log_loss", cv=cv).fit(X, y)
    model = search.best_estimator_
    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    low, high = zones(oof, y)
    z = np.log(oof / (1 - oof)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6).fit(z, y)

    p, yt = model.predict_proba(test[FEATURES])[:, 1], test["y"].to_numpy()  # opened once
    site_sex = {}
    for col in ("site", "sex"):
        for v, g in test.assign(p=p).groupby(col):
            site_sex[f"{col}={v}"] = {"patients": len(g), "diseased": int(g.y.sum()),
                                      "accuracy": ((g.p >= .5) == g.y).mean(),
                                      "auc": roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else None}
    q = pd.qcut(p, 5)
    calib = test.assign(p=p).groupby(q, observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    rep = {"C": float(search.best_params_["model__C"]), "low": low, "high": high,
           "dev_calibration_slope": float(slope.coef_[0][0]), "dev_calibration_intercept": float(slope.intercept_[0]),
           "train_auc": roc_auc_score(y, model.predict_proba(X)[:, 1]),
           "dev_out_of_fold": summary(oof, y, low, high), "test": summary(p, yt, low, high),
           "test_ci95": boot(p, yt, low, high), "test_groups": site_sex,
           "test_calibration": calib.round(3).to_dict("records")}
    json.dump(rep, open(ROOT / "reports" / "final_metrics.json", "w"), indent=1, default=float)
    joblib.dump(model, ROOT / "models" / "cardiosure.joblib")
    _, bundle = fit_bundle(dev, float(search.best_params_["model__C"]), low, high)
    json.dump(bundle, open(ROOT / "models" / "cardiosure.json", "w"))
    print(json.dumps(rep, indent=1, default=float))
