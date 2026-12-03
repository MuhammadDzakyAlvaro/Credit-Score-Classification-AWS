"""
data_ingestion_aws.py
Versi cloud dari data_ingestion.py.
Mengambil raw dataset (data_C.csv) dari AWS S3, bukan dari disk lokal,
lalu menyimpannya ke folder 'ingested/' seperti pipeline local.
"""

from pathlib import Path
import pandas as pd
from s3_utils import download_file, RAW_DATA_PREFIX, S3_BUCKET

BASE_DIR     = Path(__file__).parent
INGESTED_DIR = BASE_DIR / "ingested"
RAW_S3_KEY   = RAW_DATA_PREFIX + "data_C.csv"
LOCAL_RAW    = BASE_DIR / "data_C.csv"
OUTPUT_FILE  = INGESTED_DIR / "data_C.csv"


def ingest_data():
    """Download raw data dari S3, lalu salin ke folder ingested/."""
    INGESTED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[DATA INGESTION - AWS] Mengambil data dari s3://{S3_BUCKET}/{RAW_S3_KEY}")
    download_file(RAW_S3_KEY, str(LOCAL_RAW))

    df = pd.read_csv(LOCAL_RAW)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"[DATA INGESTION - AWS] Success — {len(df)} rows loaded from S3.")
    return OUTPUT_FILE


if __name__ == "__main__":
    ingest_data()
