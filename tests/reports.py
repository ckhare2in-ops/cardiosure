"""Made-up reports with known answers, including wording meant to fool the reader."""
import random

CP = {1: "typical angina", 2: "atypical angina", 3: "non-anginal", 4: "asymptomatic"}
ECG = {0: "normal", 1: "ST-T wave abnormality", 2: "left ventricular hypertrophy"}


def random_reports(n, seed=0):
    r, out = random.Random(seed), []
    for i in range(n):
        p = dict(age=r.randint(30, 78), sex=r.randint(0, 1), cp=r.randint(1, 4), trestbps=r.randint(95, 190),
                 chol=r.randint(130, 390), thalach=r.randint(80, 195), exang=r.randint(0, 1),
                 oldpeak=r.randint(1, 40) / 10, restecg=r.randint(0, 2))
        g = r.randint(75, 220)
        p["fbs"] = int(g > 120)
        s = "male" if p["sex"] else "female"
        yn = "yes" if p["exang"] else "no"
        text = [
            f"{p['age']}-year-old {s}. Chest pain: {CP[p['cp']]}. BP {p['trestbps']}/80 mmHg.\nTotal cholesterol {p['chol']} mg/dL, "
            f"HDL 44. Fasting glucose {g} mg/dL.\nResting ECG: {ECG[p['restecg']]}.\nPeak heart rate {p['thalach']} bpm. "
            f"Exercise-induced angina: {yn}. ST depression {p['oldpeak']} mm.",
            f"Age: {p['age']}\nSex: {s.title()}\nSymptoms: {CP[p['cp']]}\nBlood pressure: {p['trestbps']}/76\nHDL cholesterol: 51 mg/dl\n"
            f"Serum cholesterol: {p['chol']} mg/dl\nFasting blood sugar: {g}\nResting ECG {ECG[p['restecg']]}\n"
            f"Maximum heart rate: {p['thalach']}\nExertion-induced angina: {yn}\nST segment depression: {p['oldpeak']} mm",
        ][i % 2]
        out.append((text, p))
    return out


TRICKY = [
    ("Father had a heart attack at age 48. Patient is a 61 year old woman, denies any chest pain. BP 128/74.",
     dict(age=61, sex=0, cp=4, trestbps=128)),
    ("52 yo male. HDL cholesterol 38 mg/dl. LDL cholesterol 160 mg/dl. No ST depression. No chest pain during exercise.",
     dict(age=52, sex=1, oldpeak=0, exang=0)),
    ("Age/Sex: 47/F\nCholesterol, total: 6.2 mmol/L\nBP: 118/70", dict(age=47, sex=0, chol=239.8, trestbps=118)),
    ("66 y/o man. Thallium scan: reversible defect. Fluoroscopy: 2 major vessels.", dict(age=66, sex=1, thal=7, ca=2)),
    ("Aged 58, gentleman. Pressure one hundred and forty over ninety.", dict(age=58, sex=1, trestbps=140)),
    ("Sex: M  Age: 70. No history of typical angina. Max HR 85% of predicted.", dict(age=70, sex=1)),
]


def grade(reader, cases):
    right = wrong = missed = 0
    bad = []
    for text, truth in cases:
        got = {k: v["value"] for k, v in reader(text)["values"].items()}
        for k in set(got) | set(truth):
            if k not in got:
                missed += 1
                bad.append(("missed", k, text[:60]))
            elif k in truth and abs(got[k] - truth[k]) < 0.11:
                right += 1
            else:
                wrong += 1
                bad.append(("wrong", k, got[k], text[:60]))
    return right, wrong, missed, bad
