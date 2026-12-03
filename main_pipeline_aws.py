"""
main_pipeline_aws.py
Orkestrasi pipeline machine learning berbasis CLOUD (AWS):

    Step 1: Data Ingestion   -> download raw data dari S3
    Step 2: Preprocessing    -> sama seperti pipeline lokal (preprocess.py)
    Step 3: Training         -> sama seperti pipeline lokal (train.py),
                                 lalu upload artifacts + mlflow log ke S3

Jalankan script ini di EC2 instance (atau sebagai SageMaker Processing/
Training Job entry point). Lihat README_AWS_DEPLOYMENT.md untuk cara
menjalankannya end-to-end di AWS.
"""

from data_ingestion_aws import ingest_data
from preprocess import CreditScorePreprocessor
from train_aws import train_and_upload


def run_pipeline():
    print("\n" + "=" * 60)
    print("   CREDIT SCORE CLASSIFICATION — CLOUD ML PIPELINE (AWS)")
    print("=" * 60)

    print("\n[STEP 1] DATA INGESTION (dari S3)")
    print("-" * 45)
    ingest_data()

    print("\n[STEP 2] PREPROCESSING")
    print("-" * 45)
    preprocessor = CreditScorePreprocessor()
    preprocessor.run(data_path="ingested/data_C.csv")

    print("\n[STEP 3] TRAINING, MLFLOW LOGGING & UPLOAD KE S3")
    print("-" * 45)
    train_and_upload()

    print("\n" + "=" * 60)
    print("   CLOUD PIPELINE COMPLETE")
    print("=" * 60)
    print("Artifacts tersimpan di S3 (folder artifacts/ dan mlflow/).")
    print("Streamlit app (app_aws.py) akan menarik model terbaru dari S3.")


if __name__ == "__main__":
    run_pipeline()
