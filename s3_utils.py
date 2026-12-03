"""
s3_utils.py
Utility functions untuk komunikasi dengan AWS S3.
Dipakai oleh data_ingestion_aws.py, train_aws.py, dan app_aws.py.

Kredensial AWS TIDAK di-hardcode di sini. Ada 2 cara boto3 mendapat kredensial
(pilih salah satu, sesuai instruksi di README_AWS_DEPLOYMENT.md):
  1. IAM Role yang di-attach ke EC2 instance (RECOMMENDED, tidak perlu access key)
  2. Environment variables: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
     (atau file ~/.aws/credentials hasil `aws configure`)
"""

import os
import boto3
from botocore.exceptions import ClientError

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
S3_BUCKET = os.environ.get("S3_BUCKET_NAME", "credit-score-mlops-<NIM>")   # ganti dengan nama bucket Anda
AWS_REGION = os.environ.get("AWS_DEFAULT_REGION", "ap-southeast-1")

# Struktur folder (prefix) di dalam bucket
RAW_DATA_PREFIX     = "raw-data/"
ARTIFACTS_PREFIX    = "artifacts/"
MLFLOW_PREFIX       = "mlflow/"

_s3_client = None


def get_s3_client():
    """Singleton boto3 S3 client."""
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3", region_name=AWS_REGION)
    return _s3_client


# ─────────────────────────────────────────────
# UPLOAD
# ─────────────────────────────────────────────
def upload_file(local_path: str, s3_key: str, bucket: str = S3_BUCKET):
    """Upload single file ke S3."""
    s3 = get_s3_client()
    s3.upload_file(local_path, bucket, s3_key)
    print(f"[S3 UPLOAD] {local_path} -> s3://{bucket}/{s3_key}")


def upload_dir(local_dir: str, s3_prefix: str, bucket: str = S3_BUCKET):
    """Upload seluruh isi folder secara rekursif ke S3."""
    for root, _, files in os.walk(local_dir):
        for fname in files:
            local_path = os.path.join(root, fname)
            rel_path = os.path.relpath(local_path, local_dir)
            s3_key = os.path.join(s3_prefix, rel_path).replace("\\", "/")
            upload_file(local_path, s3_key, bucket)


# ─────────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────────
def download_file(s3_key: str, local_path: str, bucket: str = S3_BUCKET):
    """Download single file dari S3."""
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    s3 = get_s3_client()
    s3.download_file(bucket, s3_key, local_path)
    print(f"[S3 DOWNLOAD] s3://{bucket}/{s3_key} -> {local_path}")


def download_dir(s3_prefix: str, local_dir: str, bucket: str = S3_BUCKET):
    """Download seluruh objek dengan prefix tertentu dari S3 ke folder lokal."""
    s3 = get_s3_client()
    os.makedirs(local_dir, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    found = False
    for page in paginator.paginate(Bucket=bucket, Prefix=s3_prefix):
        for obj in page.get("Contents", []):
            found = True
            key = obj["Key"]
            rel_path = os.path.relpath(key, s3_prefix)
            local_path = os.path.join(local_dir, rel_path)
            download_file(key, local_path, bucket)
    if not found:
        print(f"[S3 DOWNLOAD] Tidak ada objek dengan prefix '{s3_prefix}' di bucket '{bucket}'")


def object_exists(s3_key: str, bucket: str = S3_BUCKET) -> bool:
    """Cek apakah suatu object sudah ada di S3."""
    s3 = get_s3_client()
    try:
        s3.head_object(Bucket=bucket, Key=s3_key)
        return True
    except ClientError:
        return False
