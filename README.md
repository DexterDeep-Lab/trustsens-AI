# TrustSense AI

**A loan-default model that knows when its own prediction should not be trusted.**

**Live demo:** https://trustsens-ai-xfqyh3fk7mjumswd3j8a8s.streamlit.app/
(The free host sleeps when idle, so the first load can take about a minute.)

---

## The idea

Most machine learning projects stop at "the model is X% accurate". That number hides a problem: a model can sound equally confident about easy cases and about cases it is likely to get wrong.

TrustSense AI predicts whether a borrower will default and then decides **whether that prediction deserves trust**. For every loan it returns one of three decisions:

| Decision | Meaning |
|---|---|
| **ANSWER** | Clear outcome, safe to use the prediction |
| **ANSWER WITH CAUTION** | Probably right, a reviewer may want a second look |
| **SEND TO HUMAN REVIEW** | The model cannot separate repayment from default, or the applicant looks unusual |

## Headline result

On 225,611 loans from 2017-2018 that the model never trained on:

| Decision | Share of loans | Accuracy | Actual default rate |
|---|---|---|---|
| ANSWER | 44.1% | **90.0%** | 10.0% |
| ANSWER WITH CAUTION | 21.3% | 78.0% | 22.1% |
| SEND TO HUMAN REVIEW | 34.6% | **64.9%** | 35.2% |

Loans sent to a human default 3.5 times as often as loans answered automatically. The system's confidence is meaningful: it is right far more often where it says it is sure.

## How it works

```mermaid
flowchart LR
    A[Loan application] --> B[3-model XGBoost ensemble]
    B --> C[Temperature scaling<br/>calibrated probability]
    A --> D[Mahalanobis distance<br/>out-of-distribution check]
    C --> E[Conformal prediction<br/>95% and 90% sets]
    B --> F[Ensemble disagreement]
    E --> G[Trust engine<br/>decision rules]
    D --> G
    F --> G
    G --> H[FastAPI backend]
    H --> I[Streamlit app]
    H --> J[Gemini explanation<br/>and RAG assistant]
```

**Four questions the system asks itself**

| Question | Technique | Script |
|---|---|---|
| How sure am I, honestly? | Temperature scaling (calibration) | `src/calibrate.py` |
| Do my models agree? | 3-model ensemble, MC Dropout MLP | `src/failure_predictor.py`, `src/mlp_mcdropout.py` |
| Have I seen applicants like this? | Mahalanobis distance (OOD detection) | `src/drift_ood.py` |
| Is one answer safe? | Conformal prediction | `src/conformal.py` |

**Where ML, deep learning and LLMs fit**

- **Machine learning:** XGBoost models make the prediction. A second XGBoost model was tested as a learned failure predictor, and SHAP explains each decision.
- **Deep learning:** an MLP with MC Dropout gives a second opinion and a second way to measure uncertainty.
- **LLM (Gemini):** it does not predict anything. It explains decisions in plain language and answers policy questions with a RAG pipeline (FAISS + sentence embeddings), citing its sources. A self-consistency check asks the same question several times and labels the answer HIGH, MEDIUM or LOW reliability.

## Data

[Lending Club accepted loans, 2007-2018](https://www.kaggle.com/datasets/josephalsadh/lending-club-loan-data-analysis-and-prediction?select=lending_club_loan_two.csv) (Kaggle). Only loans with a final outcome (Fully Paid or Charged Off) are used, about 1.35 million loans, roughly 20% defaults.

- Only columns known at the time the loan is issued are used, to **avoid data leakage** (columns such as `total_pymnt`, `recoveries` and `last_pymnt_d` are excluded).
- **Time-based split:** train 2012-2015, calibration 2016, test 2017-2018. The test years are a real distribution shift.
- The dataset is not included in this repository. Check its license on the Kaggle page before use.

## Results

### Ablation: what each component adds (test set)

| Setup | AUROC | ECE | Error-detection AUROC | Acc @ 50% coverage | Acc @ 80% coverage |
|---|---|---|---|---|---|
| XGBoost (raw) | 0.7127 | 0.0394 | 0.7101 | 0.8904 | 0.8348 |
| + temperature scaling | 0.7127 | **0.0175** | 0.7101 | 0.8904 | 0.8348 |
| + 3-model ensemble | 0.7141 | 0.0176 | 0.7122 | 0.8907 | 0.8355 |
| MLP + MC Dropout (calibrated) | 0.7067 | 0.0169 | 0.7045 | 0.8880 | 0.8337 |
| Ensemble + MLP blend | 0.7137 | **0.0165** | 0.7090 | 0.8905 | 0.8357 |
| Ensemble + learned trust score | 0.7141 | 0.0176 | **0.7142** | **0.8916** | **0.8367** |

### Conformal prediction held under drift

Fitted on 2016 loans, evaluated on 2017-2018:

| Target coverage | Actual coverage | Loans answered | Accuracy when answered |
|---|---|---|---|
| 95% | 95.4% | 45.7% | 89.9% |
| 90% | 90.7% | 66.9% | 86.1% |
| 80% | 81.1% | 95.1% | 80.1% |

### Out-of-distribution detection

AUROC for separating normal loans from artificial OOD loans:

| Score | Extreme values | Impossible applicants |
|---|---|---|
| Low confidence | 0.534 | 0.570 |
| Ensemble disagreement | 0.789 | 0.694 |
| **Mahalanobis distance** | **0.9998** | **0.9869** |

Confidence alone barely notices unusual applicants. The Mahalanobis check catches almost all of them.

## Honest findings and limitations

- **Overall accuracy did not improve** (about 78.8%, the same as always predicting "repaid"). The value of the project is knowing *when* to trust the model, not a more accurate model. AUROC is about 0.71, which is typical for this dataset.
- **Calibration gave the clearest gain:** test ECE fell from 0.039 to 0.018.
- **Some components added little.** The learned failure predictor matched plain calibrated confidence (AUROC 0.714 vs 0.712), and MC Dropout uncertainty was weaker than calibrated confidence. The ensemble-disagreement rule barely changed decisions.
- Part of the accuracy gain from abstaining comes from easy cases (confident "repaid" loans).
- The OOD sets used for evaluation are artificial, so real-world OOD detection is harder.
- The 2018 default rate looks low because many 2018 loans were still unfinished when the data was collected.
- The RAG score blends embedding similarity and keyword overlap, so it is not a pure relevance measure.
- This system supports a loan officer and does not replace one. It is a student project, not a credit-decision product.

## Repository structure

```
api/                 FastAPI backend (assess, ask, explain)
app/                 Streamlit app
src/                 Pipeline scripts (one per experiment)
models/              Saved models and parameters
docs/                Charts and result tables
knowledge_base/      Documents the assistant may quote
Dockerfile           Container setup
```

## Run it locally

Requires Python 3.11 or newer.

```bash
git clone https://github.com/DexterDeep-Lab/trustsens-AI.git
cd trustsens-AI
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```
GEMINI_API_KEY=your_key
GEMINI_MODEL=your_model_id
```

Start the backend, then the app, in two terminals:

```bash
python -m uvicorn api.main:app --port 8000
python -m streamlit run app/streamlit_app.py
```

The decision engine works without a Gemini key. The explanation button and the policy assistant need one. Free-tier limits are small, so use those features sparingly.

## Reproduce the experiments

Download the Lending Club accepted file into `data/`, then run from the project root:

```bash
python src/prepare_data.py
python src/baselines.py
python src/calibrate.py
python src/failure_predictor.py
python src/conformal.py
python src/export_models.py
python src/mlp_mcdropout.py
python src/drift_ood.py
python src/ablation.py
python src/evaluate_trust.py
python src/build_index.py
```

## Docker

A `Dockerfile` is included that runs the API and the app in one container:

```bash
docker build -t trustsense .
docker run --rm -p 7860:7860 --env-file .env trustsense
```

The container setup has not yet been tested end to end on the author's machine.

## Future work

- Test on real, unlabelled out-of-distribution applicants.
- Add bootstrap confidence intervals to the ablation results.
- Add monitoring for drift in production data.
- Extend the policy knowledge base with more verified documents.

## License

MIT
