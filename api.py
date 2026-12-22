"""uvicorn api:app  (interactive docs at /docs)

A demo service with no login. Do not send real patient data to a public copy.
"""
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from cardiosure.predict import LABELS, load_model, predict, suggest
from cardiosure.report import read_report

app = FastAPI(title="CardioSure", description="Research demo for coronary artery disease. Not a medical device.")
MODEL = load_model()


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: float
    sex: int
    cp: int
    exang: Optional[int] = None
    trestbps: Optional[float] = None
    chol: Optional[float] = None
    thalach: Optional[float] = None
    oldpeak: Optional[float] = None
    fbs: Optional[int] = None
    restecg: Optional[int] = None
    ca: Optional[int] = None
    thal: Optional[int] = None


class Report(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_route(patient: Patient):
    p = patient.model_dump()
    try:
        r = predict(p, MODEL)
    except ValueError as e:
        raise HTTPException(422, str(e))
    nxt = suggest(p, MODEL)[:3] if r["zone"] == "refer" else []
    return {"probability": round(r["probability"], 4), "result": r["zone"], "stage": r["stage"], "missing": r["missing"],
            "reasons": [{"input": LABELS[k], "effect": round(v, 3)} for k, v in r["reasons"]],
            "next_tests": [{"test": k, "name": LABELS[k], "chance_to_settle": round(c, 2)} for k, c in nxt]}


@app.post("/read-report")
def read_route(report: Report):
    """Uses text rules only, so a public copy can't run up a language model bill."""
    try:
        return read_report(report.text)
    except ValueError as e:
        raise HTTPException(422, str(e))
