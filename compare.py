"""Step 1: compare models by nested cross-validation on development patients only."""
import json
import warnings

import pandas as pd
from sklearn.model_selection import (GridSearchCV, LeaveOneGroupOut,
                                     RepeatedStratifiedKFold, StratifiedKFold, cross_validate)
from sklearn.metrics import roc_auc_score

from cardiosure.data import FEATURES, ROOT, SEED, clean, load_raw, split
from cardiosure.models import candidates

warnings.filterwarnings("ignore")


def score(est, X, y):
    s = est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]
    return roc_auc_score(y, s)


def tuned(est, grid):
    inner = StratifiedKFold(4, shuffle=True, random_state=SEED)
    return GridSearchCV(est, grid, scoring="roc_auc", cv=inner) if grid else est


if __name__ == "__main__":
    dev, _ = split(clean(load_raw()))
    X, y = dev[FEATURES], dev["y"]
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows = []
    for name, (est, grid) in candidates().items():
        cv = cross_validate(tuned(est, grid), X, y, cv=outer, scoring=score,
                            return_train_score=True, n_jobs=2)
        row = {"model": name, "cv_auc": cv["test_score"].mean(),
               "se": cv["test_score"].std(ddof=1) / len(cv["test_score"]) ** .5,
               "train_auc": cv["train_score"].mean()}
        row["gap"] = row["train_auc"] - row["cv_auc"]
        # Hardest test: train on three hospitals, predict the fourth.
        if name != "baseline_guess":
            for tr, te in LeaveOneGroupOut().split(X, y, dev["site"]):
                m = tuned(est, grid).fit(X.iloc[tr], y.iloc[tr])
                row["new_" + dev["site"].iloc[te[0]]] = score(m, X.iloc[te], y.iloc[te])
        rows.append(row)
        print(pd.Series(row).to_dict(), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    real = res[~res.model.isin(["baseline_guess", "overfit_demo"])]
    best = real.loc[real.cv_auc.idxmax()]
    # One-standard-error rule: take the simplest model that ties with the best.
    chosen = real[real.cv_auc >= best.cv_auc - best.se].iloc[0].model
    json.dump({"best_cv": best.model, "chosen": chosen}, open(ROOT / "reports" / "choice.json", "w"))
    print("best:", best.model, "| chosen (one-SE rule):", chosen)
