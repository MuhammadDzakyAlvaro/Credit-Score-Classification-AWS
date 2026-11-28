# Credit-Score-Analysis
# Credit Score Analysis — End-to-End ML Pipeline, Local & AWS Deployment

Multi-class credit score classification (**Good / Standard / Poor**) on a noisy tabular dataset,
packaged as a reproducible pipeline with experiment tracking (MLflow), a Streamlit prediction app,
and a cloud deployment on AWS (S3 + SageMaker + EC2).

**Author:** [Muhammad Dzaky Alvaro](https://github.com/MuhammadDzakyAlvaro)

---

## Highlights

- **Data cleaning on a messy dataset**: numeric columns with stray characters (`'28_'`), placeholder
  categories (`'_______'`, `'!@9#%8'`), text durations (`'9 Years and 8 Months'` → months), outlier clipping.
- **Modular OOP pipeline**: ingestion → preprocessing → training → inference, each as its own module.
- **Experiment tracking with MLflow**: 3 models compared, metrics, per-class scores, confusion matrices and
  classification reports logged, models registered in the Model Registry.
- **Streamlit app** for single-customer prediction with class probabilities.
- **Cloud version on AWS**: raw data and artifacts in S3, training pipeline run on a SageMaker notebook
  instance, app served publicly from EC2.

## Results

Test set: 20% stratified split (5,000 rows), `random_state=42`.

| Model | Accuracy | F1 (weighted) |
|---|---|---|
| Logistic Regression | 0.684 | 0.681 |
| Random Forest | 0.716 | 0.715 |
| **XGBoost** (selected) | **0.717** | **0.717** |

XGBoost and Random Forest are effectively tied (about 0.1 point apart), so the ranking between them
should not be over-read. XGBoost per-class scores:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Good | 0.61 | 0.63 | 0.62 | 890 |
| Poor | 0.74 | 0.68 | 0.71 | 1,454 |
| Standard | 0.74 | 0.77 | 0.75 | 2,656 |

`Good` is the hardest class (smallest, 18% of the data); `Standard` is the majority (53%).

## Pipeline

```
data_C.csv ─► data_ingestion ─► preprocess ─► train (LogReg / RandomForest / XGBoost)
                                                  │            └─► MLflow tracking + Model Registry
                                                  └─► best_model.pkl ─► inference ─► Streamlit app
```

| Step | Module | What it does |
|---|---|---|
| 1 | `data_ingestion.py` | Loads the raw CSV into `ingested/` |
| 2 | `preprocess.py` | Drops identity columns, cleans noise, parses `Credit_History_Age`, clips outliers, stratified split |
| 3 | `train.py` | Imputation + scaling + one-hot encoding in a scikit-learn `Pipeline`; trains 3 models; logs to MLflow; saves the best by weighted F1 |
| – | `main_pipeline.py` | Runs steps 1–3 in order |
| – | `inference.py` | Loads the saved model and predicts for one customer |
| – | `app.py` | Streamlit UI |

The exploratory work is in `EDA_and_Modelling.ipynb`. It is the first iteration: in it several numeric
columns (`Age`, `Annual_Income`, `Num_of_Loan`, ...) were still read as text and treated as categorical.
The pipeline's `preprocess.py` fixes this by converting them to numbers, which is why the model ranking
there differs from the final results above.

## Repository layout

```
Credit-Score-Analysis/
├── credit_score_project/   # pipeline code, notebook, Streamlit app, trained artifacts
├── step_AWS/               # screenshots of the AWS deployment steps
└── README.md
```

## Run locally

> Adjust the folder to wherever `main_pipeline.py` lives in your clone.

```bash
git clone https://github.com/MuhammadDzakyAlvaro/Credit-Score-Analysis.git
cd Credit-Score-Analysis/credit_score_project/credit_score_project

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the dataset as `data_C.csv` next to the scripts (it is not redistributed here), then:

```bash
python main_pipeline.py            # ingest -> preprocess -> train -> save best model
streamlit run app.py               # prediction app on http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db   # experiment tracking on http://localhost:5000
```

## AWS deployment

Run on an AWS Academy Learner Lab account (`us-east-1`).

| Stage | Service | Details |
|---|---|---|
| Storage | **S3** | One private bucket with `raw-data/`, `artifacts/`, `mlflow/` prefixes; dataset uploaded to `raw-data/` |
| Training | **SageMaker notebook instance** | `ml.t3.medium`, default `LabRole`; `main_pipeline_aws.py` pulls data from S3, trains, and uploads model, config and MLflow logs back to S3 |
| Serving | **EC2** | `t3.medium`, Ubuntu 24.04; repo cloned, dependencies installed in a venv, Streamlit started on port 8502 |

AWS-specific modules: `s3_utils.py`, `data_ingestion_aws.py`, `train_aws.py`, `main_pipeline_aws.py`,
`app_aws.py`. They wrap the same `preprocess.py` / `train.py` / `inference.py` used locally, so the
training logic is not duplicated.

<p>
  <img src="step_AWS/9.png" alt="SageMaker notebook instance configuration" width="48%">
  <img src="step_AWS/15%20ec2.png" alt="EC2 instance configuration" width="48%">
</p>

Notes for anyone reproducing this:
- The demo security group allows SSH from anywhere. Restrict port 22 to your own IP outside of a sandbox.
- Do not hardcode AWS credentials; use an IAM role or environment variables.
- Stop the SageMaker and EC2 instances when done to avoid charges.

## Local vs cloud

| | Local | AWS |
|---|---|---|
| Setup | Fast, free | Several services to configure, costs while running |
| Debugging | Errors visible directly in the terminal | Slower; logs and consoles to check |
| Access | Only on your machine unless exposed | Public URL |
| Scaling / durability | Single machine, disk-bound | Data and artifacts persist in S3; compute can be resized |

## Limitations and next steps

- **Possible optimistic metrics**: the 25,000 rows come from 11,254 distinct customers, and the split is
  random by row, so the same customer can appear in both train and test. A group-aware split
  (e.g. `GroupShuffleSplit` on `Customer_ID`) would give a more honest estimate.
- No hyperparameter search or class-imbalance handling yet.
- The dataset is a single noisy snapshot; results should not be read as real-world credit risk performance.
- Possible additions: CI checks, automated tests for the preprocessing, and a REST API (FastAPI) in front of the model.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · MLflow · Streamlit · AWS (S3, SageMaker, EC2) · boto3
