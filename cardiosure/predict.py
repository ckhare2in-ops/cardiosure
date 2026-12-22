"""Score a patient from the plain-JSON model, explain the result, and suggest the next test.

Stage 1 uses 10 routine inputs. Stage 2 updates that result when scan results are available.
"""
import json
import math

from .data import ROOT

YN = {0: "No", 1: "Yes"}
RANGES = {"age": (18, 100), "trestbps": (70, 250), "chol": (80, 650), "thalach": (50, 220), "oldpeak": (-3, 7)}
OPTIONS = {
    "sex": {1: "Male", 0: "Female"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Other chest pain", 4: "No pain"},
    "exang": YN, "fbs": YN,
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "Thickened left ventricle"},
    "ca": {0: "None", 1: "One", 2: "Two", 3: "Three"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
REQUIRED = ("age", "sex", "cp")
SCANS = ("ca", "thal")
LABELS = {"age": "Age", "sex": "Sex", "cp": "Type of chest pain", "exang": "Chest pain during exercise",
          "trestbps": "Resting blood pressure", "chol": "Cholesterol",
          "thalach": "Heart rate reached in exercise", "oldpeak": "ST depression on exercise ECG",
          "fbs": "Fasting blood sugar above 120 mg/dl", "restecg": "Resting ECG",
          "ca": "Major vessels seen on fluoroscopy", "thal": "Thallium heart scan"}
ROUTINE = [k for k in LABELS if k not in SCANS]
MAX_MISSING = 2      # more missing routine inputs than this and no call is made (chosen on development patients)
MIN_CHANCE = 0.10    # a test less likely than this to settle the case is not suggested


def load_model():
    return json.loads((ROOT / "models" / "cardiosure.json").read_text())


def blank(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def validate(patient):
    errors = [f"{LABELS[k]} is required" for k in REQUIRED if blank(patient.get(k))]
    for k, (lo, hi) in RANGES.items():
        v = patient.get(k)
        if not blank(v) and not lo <= v <= hi:
            errors.append(f"{LABELS[k]} must be between {lo} and {hi}")
    for k, ok in OPTIONS.items():
        v = patient.get(k)
        if not blank(v) and v not in ok:
            errors.append(f"{LABELS[k]} has an unknown code: {v}")
    return errors


def contributions(m, patient):
    """Stage 1 log-odds added by each input. hr_pct is folded into exercise heart rate."""
    p = dict(patient)
    known = not blank(p.get("thalach")) and not blank(p.get("age"))
    p["hr_pct"] = p["thalach"] / (220 - p["age"]) if known else None
    out = {}
    for k, c in m["numeric"].items():
        v = c["median"] if blank(p.get(k)) else p[k]
        name = "thalach" if k == "hr_pct" else k
        out[name] = out.get(name, 0) + c["coef"] * (v - c["mean"]) / c["scale"]
    for k, c in m["binary"].items():
        out[k] = c["coef"] * (c["mode"] if blank(p.get(k)) else p[k])
    for k, c in m["categorical"].items():
        out[k] = c["coef"][str(int(c["mode"] if blank(p.get(k)) else p[k]))]
    return out


def score(patient, m):
    """Probability and per-input log-odds compared with the average patient."""
    con = contributions(m, patient)
    z = m["intercept"] + sum(con.values())
    rel = {k: v - m["base"][k] for k, v in con.items()}
    scans = [k for k in SCANS if not blank(patient.get(k))]
    if scans:
        s = m["stage2"]["+".join(scans)]
        rel = {k: v * s["z"] for k, v in rel.items()}
        z = s["intercept"] + s["z"] * z
        for k in scans:
            v = s["ca"] * patient[k] if k == "ca" else s["thal"][str(int(patient[k]))]
            z += v
            rel[k] = v - s["base"][k]
    return 1 / (1 + math.exp(-z)), rel


def zone_of(p, m, patient):
    """After a scan, ruling disease out needs a lower probability (chosen in stage2.py's cross-validation)."""
    low = m["low_after_scan"] if any(not blank(patient.get(k)) for k in SCANS) else m["low"]
    return "unlikely" if p < low else "likely" if p >= m["high"] else "refer"


def predict(patient, m=None):
    m = m or load_model()
    errors = validate(patient)
    if errors:
        raise ValueError("; ".join(errors))
    p, rel = score(patient, m)
    missing = [k for k in ROUTINE if blank(patient.get(k))]
    zone = "refer" if len(missing) > MAX_MISSING else zone_of(p, m, patient)
    reasons = sorted(((k, v) for k, v in rel.items() if not blank(patient.get(k))), key=lambda t: -abs(t[1]))
    return {"probability": p, "zone": zone, "reasons": reasons, "missing": missing,
            "stage": 2 if any(not blank(patient.get(k)) for k in SCANS) else 1}


def suggest(patient, m=None, skip=()):
    """Rank missing tests by the chance that the result would settle an unsure case.

    Each test's possible results are taken from real training patients with a similar probability.
    Routine tests come before scans, because scans cost more and some involve radiation. The chance
    shown for a scan includes doing the other scan too if the first one isn't enough.
    """
    m = m or load_model()
    p, _ = score(patient, m)

    def settled(new):
        return zone_of(score(new, m)[0], m, new) != "refer"

    out = []
    for k in [k for k in ROUTINE if k in m["donors"]] + list(SCANS):
        if k in skip or not blank(patient.get(k)):
            continue
        other = next((s for s in SCANS if s != k), None) if k in SCANS else None
        ahead = other and other not in skip and blank(patient.get(other))
        tot = now = later = 0.0
        for row in m["donors"]["scans" if k in SCANS else k]:
            dp, n, vals = row[0], row[-1], dict(zip(SCANS, row[1:-1])) if k in SCANS else {k: row[1]}
            w = n * math.exp(-((dp - p) / 0.1) ** 2 / 2)
            one = settled({**patient, k: vals[k]})
            tot += w
            now += w * one
            later += w * (one or bool(ahead and settled({**patient, **vals})))
        out.append((k, later / tot if tot else 0.0, now / tot if tot else 0.0))
    out.sort(key=lambda t: (-round(t[2], 9), -round(t[1], 9)))
    out = [(k, chance) for k, chance, _ in out]
    many = sum(blank(patient.get(k)) for k in ROUTINE) > MAX_MISSING
    routine = [t for t in out if t[0] not in SCANS and (many or t[1] >= MIN_CHANCE)]
    return routine + [t for t in out if t[0] in SCANS and t[1] >= MIN_CHANCE]
