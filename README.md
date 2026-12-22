# CardioSure: heart disease diagnosis that knows when it isn't sure

Predicts whether a patient has coronary artery disease (over 50% narrowing of a major heart vessel,
confirmed by angiography) from 10 routine clinical inputs. It gives a calibrated probability, explains
it, and when the evidence is unclear it suggests the most useful next test or refers the patient to a
doctor instead of guessing.

**[Try the live demo](https://ckhare2in-ops.github.io/cardiosure/docs/)**. Research and portfolio project, not a medical device.

![CardioSure showing a probability of heart disease](docs/screenshot.png)

## How it works

1. **Read** a report: a camera photo, a PDF (scanned ones too) or pasted text, all on your own computer. A language model or simple text rules pull out the values. Values
   whose quote isn't really in the report are thrown away.
2. **Confirm.** The LangGraph workflow pauses, and a person checks every value before anything is scored.
3. **Score** with stage 1, which uses 10 routine inputs.
4. **Ask.** If unsure, it pauses again and suggests the missing test most likely to settle the case,
   with routine tests before scans.
5. **Score again.** Scan results (`ca`, `thal`) go into a small stage 2 model that updates stage 1.

The probability always comes from the trained models, never from a language model.

## Results on 184 locked patients (stage 1), scored once

| Measure | Result | 95% interval |
|---|---|---|
| AUC | 0.876 | 0.822 to 0.922 |
| Accuracy, everyone | 81.0% | 75.0% to 86.4% |
| Sensitivity | 85.3% | 78.0% to 91.7% |
| Specificity | 75.6% | 66.2% to 84.4% |
| Accuracy when it gives an answer (67% of patients) | 89.5% | 83.7% to 94.5% |

Of 52 patients called "unlikely", 4 had the disease. Of 72 called "likely", 9 did not (87.5% precision,
just under the 90% target set in development).

## Do the second stage and test suggestions help?

Cross-validated on 240 Cleveland development patients, repeated 3 times (`stage2.py`):

| | Routine tests only | Suggested tests, then scans |
|---|---|---|
| Patients answered | 60% | 72% |
| Accuracy when answered | 88.7% | 86.9% |
| Diseased among those called "unlikely" | 10.7% | 12.6% |
| Tests used, beyond age, sex and chest pain | 7.0 | 5.3 |
| Scans per patient | 0 | 0.21 |

- Adding both scans raised AUC from 0.858 to 0.901 on these patients.
- **It isn't proven at other hospitals.** On 104 patients elsewhere, the thallium scan alone gave no
  gain (AUC 0.797 before, 0.793 after).
- Ordering tests at random answered about as many patients (71%) but needed 6.5 tests and 0.68 scans
  each. The saving comes from not suggesting a test with under a 10% chance of settling the case.
- On 57 locked Cleveland patients the full flow answered 42 and got 40 right. Treat this as a rough
  check: it is a small group, and it was scored more than once. The first run showed that the 26%
  "unlikely" cut-off was too lenient after a scan. It was changed to 15% using development patients only.

## Report reading

Tested on 28 sample reports from MTSamples, a public collection of medical transcriptions (American
wording). The correct values are in `tests/clinical_labels.json`; the report text is not included.

| | Right | Wrong | Missed |
|---|---|---|---|
| First version, 12 stress test reports (47 values) | 31 | 6 | 15 |
| First version, 16 fresh reports (44 values) | 31 | 5 | 12 |
| **Improved version, the same 16 fresh reports, before seeing them** | **33** | **2** | **10** |

**The last row, 75% found, is the honest estimate for new wording.** Those mistakes were then fixed, so all
91 values now read correctly, but that no longer measures anything new. No Indian treadmill printout has
been tested. Heart rate, ST change and exercise pain are skipped when the stress was caused by a drug,
because the model learned from exercise tests.

Photos are turned into text on the computer by RapidOCR. On 16 simulated photos of printed reports
(tilted, shadowed and blurred) 157 of 160 values were read correctly, 3 were missed and none were wrong.
Real photos will be harder. Handwriting is not supported. That is why a person must confirm every value.

## Why logistic regression

Nested cross-validation on 734 development patients. The rule was set in advance: take the simplest
model within one standard error of the best.

| Model | Training AUC | Validation AUC | Gap |
|---|---|---|---|
| **Logistic regression (chosen)** | 0.887 | 0.877 | 0.010 |
| XGBoost | 0.905 | 0.878 | 0.026 |
| Random forest | 0.936 | 0.873 | 0.063 |
| Small neural network | 0.832 | 0.815 | 0.016 (underfits) |
| Untuned deep XGBoost, for contrast | 1.000 | 0.842 | 0.158 (overfits) |

Interactions made it worse. An ensemble gained 0.003 AUC and adding three extra test results gained
0.007 (standard error 0.006), too little to justify the complexity or needing those scans. See `reports/experiments.csv`.

## Data traps found and fixed

- Cholesterol is recorded as 0 for every Swiss patient, and 93% of them are diseased. Left alone, a
  model learns to recognise the hospital. Doing so raised cross-validated AUC to 0.890 but cut AUC on
  unseen hospitals to 0.800.
- `ca`, `thal` and `slope` are mostly missing outside Cleveland, so stage 1 leaves them out.
  Stage 2 uses `ca` and `thal`, trained on Cleveland only.
- A popular 1,190-row version of this data contains 272 duplicate rows, which can leak between
  training and test sets. This project uses the original four files.

## Limits

- Only 918 patients, collected in the 1980s, all already referred for angiography (55% diseased).
  Probabilities will be too high for the general population.
- On a hospital it has never seen, AUC ranged from 0.75 to 0.90.
- Only 42 women in the test set. The Swiss test group has 2 healthy patients.
- "No chest pain" raises the predicted risk. That reflects who was sent for angiography, not biology.

## Run it

Needs Python 3.12 or newer.

```
pip install -r requirements.txt
streamlit run app.py       # the app
uvicorn api:app            # the API, with docs at http://localhost:8000/docs
python -m pytest           # 16 tests
```

To read reports with a language model, set `ANTHROPIC_API_KEY` before starting the app, then turn on the
switch. The report text is then sent to that provider, so use made-up reports only. To use another
provider, set `CARDIOSURE_MODEL` (for example `openai:<model name>`) and install its LangChain package.

Rebuild everything, in this order: `compare.py` (about 3 minutes), `improve.py`, `train.py`, `stage2.py`.

With Docker: `docker build -t cardiosure .` then `docker run -p 8000:8000 cardiosure`.
GitHub runs the tests and builds the image on every push. The API has no login, so a public copy is
for demos only.

The live demo is the static page in `docs/`, served by GitHub Pages. It runs the same model in the browser.

Data: Janosi, Steinbrunn, Pfisterer and Detrano (1989), Heart Disease, UCI Machine Learning
Repository, https://doi.org/10.24432/C52P4X, CC BY 4.0. Files were downloaded from a GitHub mirror
(jeffheaton/proben1) and matched byte for byte against a second mirror.
