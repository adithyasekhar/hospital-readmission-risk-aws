# Hospital Readmission Risk: Explainable, Fairness-Audited ML on AWS SageMaker

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-orange)
![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker%20Serverless-FF9900?logo=amazonaws&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-8A2BE2)
![Fairlearn](https://img.shields.io/badge/Fairness-Fairlearn-2ea44f)

Predicts which diabetic patients are likely to be **readmitted within 30 days** of discharge, so a care team
with limited time can call the right patients first. The model is trained on **~100,000 real hospital
encounters from 130 US hospitals**, explained with SHAP, audited for fairness across race, gender and age, and
deployed as a **pay-per-request SageMaker Serverless endpoint**.

> **Why it matters:** 30-day readmissions cost US hospitals billions each year and are penalised under the
> CMS Hospital Readmissions Reduction Program. Even a modest model is useful when it's used to rank a
> limited outreach list.

## Results (held-out test set: 19,686 encounters from 13,985 unseen patients)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression (baseline) | 0.661 | 0.205 | 0.093 |
| **XGBoost** (early-stopped, 422 trees) | **0.671** | **0.218** | **0.092** |
| Random guess | 0.500 | 0.109 | n/a |

**What the model buys a care team** (XGBoost ranking vs. calling patients at random):

| Patients contacted | Readmissions caught | Precision | Lift vs. random |
|---|---|---|---|
| Top 5% | 14.6% | 31.7% | **2.9x** |
| Top 10% | 24.2% | 26.3% | **2.4x** |
| Top 20% | 38.5% | 20.9% | 1.9x |
| Top 30% | 51.9% | 18.8% | 1.7x |

<p align="center"><img src="figures/capacity_curve.png" width="480"></p>

An honest note on the AUC: 30-day readmission from administrative data is a hard problem. Published work on
this dataset typically reports ROC-AUC in the 0.64-0.70 range, and many higher numbers come from letting the
same patient appear in both train and test. This project splits **by patient**, so the score reflects
performance on people the model has never seen.

![Model performance](figures/model_performance.png)

The model is **well calibrated** (right panel): when it says 20%, about 20% of those patients come back. That
lets the risk score be used directly as a probability.

## What drives risk (SHAP)

![SHAP summary](figures/shap_summary.png)

1. **Prior inpatient visits** are by far the strongest signal: patients with 3+ admissions in the past year are
   readmitted at 26%, about 2.3x the 11.4% base rate.
2. **Discharge destination**: going home (`discharge_disposition_id_1`) lowers risk; transfers raise it, most of
   all to a rehab facility (`id_22`: 28% readmitted vs. 9% for patients sent home).
3. **Total prior utilisation**, **age**, **number of diagnoses** and **number of active diabetes medications**
   follow.

![EDA](figures/eda_risk_factors.png)

## Fairness audit

Race and gender are **not** model inputs, but they can still leak in through correlated features, so the model
is audited at the operating point a hospital would actually use (flag the top 20%):

![Fairness audit](figures/fairness_audit.png)

| Group | Flagged | Readmissions caught (recall) | Actual readmission rate |
|---|---|---|---|
| African American (n=3,770) | 22.4% | 40.2% | 11.2% |
| Caucasian (n=14,724) | 19.9% | 38.2% | 11.0% |
| Hispanic (n=388) | 15.7% | 32.3% | 8.0% |
| Female / Male | 20.8% / 19.1% | 38.1% / 39.0% | 10.8% / 10.9% |

**Takeaways:**
- Differences in *how often* a group is flagged mostly track real differences in readmission rates.
- Gender and age gaps in recall are small (about 1 and 3 percentage points).
- Recall for Hispanic patients is about 6 points lower. With only around 31 readmissions in that test group, the
  estimate is noisy, but this is exactly the kind of gap to keep monitoring in production before relying on the
  model for that population.

## Architecture

```mermaid
flowchart LR
    A[UCI dataset<br/>101,766 encounters] -->|upload| B[(Amazon S3)]
    B --> C[SageMaker Processing Job<br/>scikit-learn container, ml.t3.medium<br/>features.py + train.py]
    C -->|model.tar.gz| B
    B --> D[SageMaker Serverless Endpoint<br/>inference.py]
    E[Care-team app / batch job] -->|JSON encounter| D
    D -->|risk score + tier| E
```

- **Same code everywhere:** `src/train.py` runs unchanged on a laptop, as a SageMaker Processing job (the
  default) or as a SageMaker Training job (`--training-job`), and `src/features.py` is shared by training and
  inference.
- **Why a Processing job:** new AWS accounts start with a quota of 0 for every SageMaker *training-job* instance
  type, but `ml.t3.medium` *processing* jobs are allowed by default. Both run the same script in the same
  container, so the model is pickled with exactly the library versions the endpoint serves it with.
- **Serverless inference:** no always-on instance, so it costs nothing while idle.
- **Risk tiers sized to capacity:** the endpoint returns `high` (top 10%), `medium` (next 20%) or `low`, with
  thresholds learned during training.

```json
POST /invocations  {"instances": [{"age": "[70-80)", "time_in_hospital": 5, "number_inpatient": 3, "diag_1": "428", ...}]}
-> {"predictions": [{"readmission_risk": 0.1874, "risk_tier": "medium"}]}
```

## AWS deployment (live run, December 2026)

| | Result |
|---|---|
| Training | SageMaker Processing job on `ml.t3.medium`, scikit-learn 1.2-1 container, 702 trees after early stopping |
| Cloud-trained model, same held-out test set | ROC-AUC **0.6725**, PR-AUC 0.221, Brier 0.092. Top 10% outreach catches 24.4% of readmissions (**2.44x lift**) |
| Endpoint | `readmission-risk-serverless`, SageMaker Serverless Inference (3 GB, max concurrency 2), us-east-2 |
| Latency (warm, 20 single-patient requests from a laptop) | median **881 ms**, p90 961 ms |
| Cost | Training job about $0.01, endpoint $0 while idle (pay per request) |

The cloud model's numbers differ from the laptop run in the third decimal place because the container uses
XGBoost 1.7.6 rather than 3.x.

## Methodology

- **Cohort:** removed encounters ending in death or hospice (those patients can't be readmitted), following
  Strack et al. (2014). Target is `readmitted == "<30"` (11.5% positive).
- **Leakage prevention:** patient-grouped train/test split (`GroupShuffleSplit` on `patient_nbr`), plus a
  patient-grouped validation split for early stopping. The vocabulary (top medical specialties) is learned on
  training patients only.
- **Features:** ICD-9 diagnoses grouped into clinical chapters, utilisation counts, lab results (A1C, glucose),
  23 diabetes medications summarised as "active" and "changed" counts, and admission and discharge codes.
- **Models:** an L2-regularised logistic regression baseline and XGBoost with early stopping on PR-AUC.
- **Evaluation:** ROC-AUC, PR-AUC (better suited to an 11% positive rate), Brier score, calibration, and
  capacity-based recall and lift.

## Run it

```bash
pip install -r requirements.txt
# data: https://archive.ics.uci.edu/dataset/296  ->  ../../data/uci/diabetic_data.csv
python src/train.py      # trains both models, writes reports/metrics.json and model/model.joblib
python src/analyze.py    # EDA, SHAP, fairness audit -> figures/
```

### Deploy on AWS

```bash
aws login                 # or: aws configure sso
python aws/setup_role.py  # one-time: IAM execution role for SageMaker
python aws/deploy.py      # S3 upload -> SageMaker job trains model -> serverless endpoint -> test request
python aws/teardown.py    # delete the endpoint when finished
```

**Measured cost:** about $0.01 for the training job, fractions of a cent per 1,000 predictions, and pennies
for S3. No idle charges.

## Limitations and next steps

- The data is from 1999-2008 and ICD-9 coded. A real deployment would need retraining on current ICD-10 data
  and prospective validation.
- There are no social-determinants features (housing, transport), which are known to be strong predictors.
- Next steps: SageMaker Model Monitor for drift, per-group threshold analysis, and a Lambda + API Gateway
  front end.

## Data and citation

Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical
Database Patient Records.* BioMed Research International. Dataset:
[UCI ML Repository #296](https://archive.ics.uci.edu/dataset/296) (CC BY 4.0). The data is de-identified and
contains no direct patient identifiers.
