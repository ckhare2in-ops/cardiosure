"""Step 4: is the second stage worth it, and does the 'which test next?' suggestion help?

Everything is chosen on development patients. The Cleveland part of the locked test is scored at the end.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate

from cardiosure.data import FEATURES, ROOT, SEED, clean, load_raw, split
from cardiosure.fit import fit_bundle, scan_matrix
from cardiosure.models import pipe
from cardiosure.predict import REQUIRED, ROUTINE, SCANS, load_model, predict, score, suggest

warnings.filterwarnings("ignore")
ORDERABLE = [k for k in ROUTINE if k not in REQUIRED]


def as_patient(r):
    return {k: r[k] for k in ROUTINE + list(SCANS)}


def walk(full, m, order, rng, scans=True):
    """Start from age, sex and chest pain, and reveal one test at a time until the model answers."""
    p = {k: full[k] for k in REQUIRED}
    used = 0
    while True:
        res = predict(p, m)
        if res["zone"] != "refer":
            break
        left = [k for k in ORDERABLE + (list(SCANS) if scans else []) if k not in p and full[k] == full[k]]
        if not left:
            break
        if order == "suggested":
            nxt = next((k for k, _ in suggest(p, m) if k in left), None)
            if nxt is None:  # nothing left is likely to settle it
                break
        else:  # random, but still routine tests before scans
            routine = [k for k in left if k not in SCANS]
            nxt = rng.choice(routine or left)
        p[nxt] = full[nxt]
        used += 1
    return {"tests": used, "zone": res["zone"], "p": res["probability"], "scans": sum(k in p for k in SCANS)}


def report(rows, y):
    d = pd.DataFrame(rows).assign(y=y)
    a = d[d.zone != "refer"]
    ok = (a.zone == "likely") == (a.y == 1)
    return {"patients": len(d), "answered": len(a) / len(d), "accuracy_when_answered": ok.mean(),
            "correct": int(ok.sum()), "answered_n": len(a), "mean_tests": d.tests.mean(), "mean_scans": d.scans.mean(),
            "called_unlikely": int((a.zone == "unlikely").sum()),
            "unlikely_diseased": int(((a.zone == "unlikely") & (a.y == 1)).sum())}


def full_info(d, m, scans):
    rows = []
    for r in d.to_dict("records"):
        p = as_patient(r)
        res = predict({k: v for k, v in p.items() if k not in SCANS}, m)
        n = 0
        if scans and res["zone"] == "refer":  # scans only for patients stage 1 could not settle
            res, n = predict(p, m), 2
        rows.append({"tests": 7 + n, "zone": res["zone"], "scans": n})
    return report(rows, d.y.to_numpy())


if __name__ == "__main__":
    dev, test = split(clean(load_raw()))
    cfg = json.load(open(ROOT / "reports" / "final_metrics.json"))
    C, low, high = cfg["C"], cfg["low"], cfg["high"]
    out = {}

    # 1. Does each scan add anything beyond stage 1?
    z = cross_val_predict(pipe(LogisticRegression(C=C, max_iter=5000)), dev[FEATURES], dev.y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="decision_function")
    keep = ((dev.site == "cleveland") & dev[list(SCANS)].notna().all(axis=1)).to_numpy()
    c, zc = dev[keep], z[keep]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=1)
    out["cleveland_cv"] = {"patients": len(c)}
    for tests in ((), ("ca",), ("thal",), SCANS):
        s = cross_validate(LogisticRegression(C=0.3), scan_matrix(c, zc, tests), c.y, cv=cv, scoring=["roc_auc", "neg_brier_score"])
        out["cleveland_cv"]["+".join(tests) or "stage 1 only"] = {"auc": s["test_roc_auc"].mean(), "brier": -s["test_neg_brier_score"].mean()}
    o = ((dev.site != "cleveland") & dev.thal.notna()).to_numpy()
    lr = LogisticRegression(C=0.3).fit(scan_matrix(c, zc, ("thal",)), c.y)
    p1, p2 = 1 / (1 + np.exp(-z[o])), lr.predict_proba(scan_matrix(dev[o], z[o], ("thal",)))[:, 1]
    out["thal_at_other_hospitals"] = {"patients": int(o.sum()), "stage1_auc": roc_auc_score(dev.y[o], p1), "stage2_auc": roc_auc_score(dev.y[o], p2),
                                      "stage1_brier": brier_score_loss(dev.y[o], p1), "stage2_brier": brier_score_loss(dev.y[o], p2)}

    # 2. The whole flow, refitting everything without the patients being tested.
    folds = {k: [] for k in ("stage1", "two_stage", "suggested", "random")}
    ys, rng = [], np.random.default_rng(SEED)
    complete = dev[ORDERABLE + list(SCANS)].notna().all(axis=1) & (dev.site == "cleveland")
    splits = [f for seed in (7, 8, 9) for f in
              StratifiedKFold(5, shuffle=True, random_state=seed).split(dev, dev.site + dev.y.astype(str))]
    for tr, te in splits:
        _, m = fit_bundle(dev.iloc[tr].reset_index(drop=True), C, low, high)
        for r in dev.iloc[te][complete.iloc[te]].to_dict("records"):
            f = as_patient(r)
            ys.append(r["y"])
            r1 = predict({k: v for k, v in f.items() if k not in SCANS}, m)
            r2 = predict(f, m) if r1["zone"] == "refer" else r1
            folds["stage1"].append({"tests": 7, "zone": r1["zone"], "scans": 0})
            folds["two_stage"].append({"tests": 7 + 2 * (r1["zone"] == "refer"), "zone": r2["zone"], "scans": 2 * (r1["zone"] == "refer")})
            folds["suggested"].append(walk(f, m, "suggested", rng))
            folds["random"].append(walk(f, m, "random", rng))
    out["flow_cv"] = {k: report(v, np.array(ys)) for k, v in folds.items()}

    # 3. Locked Cleveland patients. Scored twice in total: the first run exposed the lenient cut-off after a
    #    scan, which was then fixed using development patients only.
    m = load_model()
    t = test[(test.site == "cleveland") & test[ORDERABLE + list(SCANS)].notna().all(axis=1)]
    out["locked_test"] = {"stage1": full_info(t, m, False), "two_stage": full_info(t, m, True),
                          "suggested": report([walk(as_patient(r), m, "suggested", rng) for r in t.to_dict("records")], t.y.to_numpy())}
    json.dump(out, open(ROOT / "reports" / "stage2_metrics.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
