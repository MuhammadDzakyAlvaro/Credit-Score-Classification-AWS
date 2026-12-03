"""
train_aws.py
Wrapper di atas train.py (CreditScoreTrainer) untuk lingkungan cloud (AWS).

Perbedaan dengan training lokal:
    1. Menjalankan proses training YANG SAMA (class & logic tidak diduplikasi,
       cukup import CreditScoreTrainer dari train.py).
    2. Setelah training selesai, seluruh artifacts (best_model.pkl,
       preprocess_config.pkl) dan mlflow tracking db diupload ke S3, sehingga
       hasil pipeline tersimpan permanen & dapat diakses layanan lain
       (mis. Streamlit app) tanpa bergantung pada disk EC2 yang sifatnya
       sementara (ephemeral).
"""

import os
from train import CreditScoreTrainer
from s3_utils import upload_file, upload_dir, ARTIFACTS_PREFIX, MLFLOW_PREFIX, S3_BUCKET


def train_and_upload():
    print("[TRAIN - AWS] Memulai training di cloud (EC2/SageMaker)...")
    trainer = CreditScoreTrainer()
    trainer.train()

    print("\n[TRAIN - AWS] Training selesai. Mengupload artifacts ke S3...")

    # 1. Upload model & config
    upload_file("artifacts/best_model.pkl",
                ARTIFACTS_PREFIX + "best_model.pkl")
    upload_file("artifacts/preprocess_config.pkl",
                ARTIFACTS_PREFIX + "preprocess_config.pkl")

    # 2. Upload processed dataset (opsional, untuk reproducibility)
    if os.path.exists("artifacts/train_processed.csv"):
        upload_file("artifacts/train_processed.csv",
                    ARTIFACTS_PREFIX + "train_processed.csv")
    if os.path.exists("artifacts/test_processed.csv"):
        upload_file("artifacts/test_processed.csv",
                    ARTIFACTS_PREFIX + "test_processed.csv")

    # 3. Upload MLflow tracking DB + artifact store (sqlite + mlruns/)
    if os.path.exists("mlflow.db"):
        upload_file("mlflow.db", MLFLOW_PREFIX + "mlflow.db")
    if os.path.isdir("mlruns"):
        upload_dir("mlruns", MLFLOW_PREFIX + "mlruns")

    print(f"\n[TRAIN - AWS] Semua artifacts berhasil diupload ke "
          f"s3://{S3_BUCKET}/{ARTIFACTS_PREFIX}")
    print("[TRAIN - AWS] Model siap digunakan oleh Streamlit app (app_aws.py).")


if __name__ == "__main__":
    train_and_upload()
