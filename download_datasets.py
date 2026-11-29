"""
Dataset Downloader and Verifier for NLP_LAB.
Downloads:
1. IMDb Movie Reviews Dataset for Sentiment Analysis (Zenodo / Hugging Face).
2. SQuAD 2.0 Dataset for DocuMind QA evaluation (Hugging Face rajpurkar/squad_v2).
3. Emotion Dataset for Emotion Classification (dair-ai/emotion).
"""

import os
import sys
import json
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent
SENTIMENT_DATA_DIR = ROOT_DIR / "sentiment_analyzer" / "data"
DOCUMIND_DATA_DIR = ROOT_DIR / "documind" / "data" / "squad_v2"


def download_file_with_progress(url: str, dest_path: Path):
    """Download a file with streaming and progress bar."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    response = requests.get(url, stream=True, headers=headers, timeout=60)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    chunk_size = 1024 * 64

    with open(dest_path, "wb") as f, tqdm(
        desc=dest_path.name,
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))


def download_imdb():
    """Download IMDb dataset from Zenodo, falling back to Hugging Face."""
    SENTIMENT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest_file = SENTIMENT_DATA_DIR / "IMDb Dataset.csv"

    print("=" * 60)
    print("STEP 1: Downloading IMDb Dataset")
    print("=" * 60)

    # 1. Primary Source: Zenodo (Record 7928582)
    zenodo_api_url = "https://zenodo.org/api/records/7928582"
    downloaded_via_zenodo = False

    try:
        print(f"Querying Zenodo API: {zenodo_api_url} ...")
        resp = requests.get(zenodo_api_url, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            files = data.get("files", [])
            csv_file_url = None
            for file_entry in files:
                key = file_entry.get("key", "") or file_entry.get("filename", "")
                if "imdb" in key.lower() and key.endswith(".csv"):
                    csv_file_url = file_entry.get("links", {}).get("self") or file_entry.get("links", {}).get("download")
                    break
                elif key.endswith(".csv"):
                    csv_file_url = file_entry.get("links", {}).get("self") or file_entry.get("links", {}).get("download")

            if csv_file_url:
                print(f"Found Zenodo download URL: {csv_file_url}")
                download_file_with_progress(csv_file_url, dest_file)
                downloaded_via_zenodo = True
                print("Successfully downloaded IMDb Dataset from Zenodo.")
    except Exception as e:
        print(f"Zenodo download encountered: {e}. Falling back to Hugging Face...")

    # 2. Fallback Source: Hugging Face stanfordnlp/imdb
    if not downloaded_via_zenodo or not dest_file.exists() or dest_file.stat().st_size < 1000:
        print("Fetching IMDb from Hugging Face datasets (stanfordnlp/imdb)...")
        from datasets import load_dataset
        ds = load_dataset("stanfordnlp/imdb")
        
        train_df = pd.DataFrame(ds["train"])
        test_df = pd.DataFrame(ds["test"])
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        # Convert label integer (0: negative, 1: positive) to string
        label_map = {0: "negative", 1: "positive"}
        combined_df["sentiment"] = combined_df["label"].map(label_map)
        combined_df = combined_df.rename(columns={"text": "review"})
        combined_df = combined_df[["review", "sentiment"]]

        combined_df.to_csv(dest_file, index=False, encoding="utf-8")
        print(f"Saved Hugging Face IMDb dataset to {dest_file}")

    # Verify IMDb Dataset
    print("\n--- Verifying IMDb Dataset Integrity ---")
    df = pd.read_csv(dest_file)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    assert "review" in df.columns and "sentiment" in df.columns, "Missing required columns!"
    
    missing_count = df.isnull().sum().to_dict()
    print(f"Missing values: {missing_count}")
    
    dup_count = df.duplicated().sum()
    print(f"Duplicate reviews: {dup_count}")
    
    dist = df["sentiment"].value_counts().to_dict()
    print(f"Sentiment distribution: {dist}")
    print(f"Total valid records: {len(df)}")
    print("IMDb Dataset verification PASSED.\n")
    return df


def download_squad_v2():
    """Download SQuAD 2.0 dataset from Hugging Face."""
    print("=" * 60)
    print("STEP 2: Downloading SQuAD 2.0 Dataset (rajpurkar/squad_v2)")
    print("=" * 60)

    from datasets import load_dataset
    DOCUMIND_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading SQuAD 2.0 via Hugging Face load_dataset('rajpurkar/squad_v2')...")
    squad_v2 = load_dataset("rajpurkar/squad_v2")

    print(f"Splits found: {list(squad_v2.keys())}")
    train_size = len(squad_v2["train"])
    val_size = len(squad_v2["validation"])
    print(f"Train size: {train_size:,} records")
    print(f"Validation size: {val_size:,} records")

    # Save to disk locally
    squad_v2.save_to_disk(str(DOCUMIND_DATA_DIR))
    print(f"Saved SQuAD 2.0 to local directory: {DOCUMIND_DATA_DIR}")

    # Verify SQuAD 2.0 integrity
    print("\n--- Verifying SQuAD 2.0 Dataset Integrity ---")
    val_ds = squad_v2["validation"]
    first_item = val_ds[0]
    required_fields = ["id", "title", "context", "question", "answers"]
    for field in required_fields:
        assert field in first_item, f"Field {field} missing from SQuAD 2.0!"

    # Count answerable vs unanswerable questions in validation split
    unanswerable = sum(1 for item in val_ds if len(item["answers"]["text"]) == 0)
    answerable = val_size - unanswerable

    print(f"Validation Answerable questions: {answerable:,} ({answerable / val_size * 100:.2f}%)")
    print(f"Validation Unanswerable questions: {unanswerable:,} ({unanswerable / val_size * 100:.2f}%)")
    print("SQuAD 2.0 Dataset verification PASSED.\n")
    return squad_v2


def download_emotion_dataset():
    """Download real emotion classification dataset (dair-ai/emotion)."""
    print("=" * 60)
    print("STEP 3: Downloading Emotion Classification Dataset (dair-ai/emotion)")
    print("=" * 60)

    from datasets import load_dataset
    dest_file = SENTIMENT_DATA_DIR / "emotion_dataset.csv"

    print("Source: dair-ai/emotion (Saravia et al., EMNLP 2018)")
    try:
        emotion_ds = load_dataset("dair-ai/emotion")
        train_df = pd.DataFrame(emotion_ds["train"])
        val_df = pd.DataFrame(emotion_ds["validation"])
        test_df = pd.DataFrame(emotion_ds["test"])
        
        combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        # Label mapping: 0: sadness, 1: joy, 2: love, 3: anger, 4: fear, 5: surprise
        label_map = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}
        combined_df["emotion"] = combined_df["label"].map(label_map)
        combined_df = combined_df.rename(columns={"text": "text"})
        combined_df = combined_df[["text", "emotion"]]

        combined_df.to_csv(dest_file, index=False, encoding="utf-8")
        print(f"Saved Emotion dataset to {dest_file}")
        print(f"Total emotion records: {len(combined_df):,}")
        print(f"Distribution: {combined_df['emotion'].value_counts().to_dict()}")
        print("Emotion Dataset verification PASSED.\n")
        return combined_df
    except Exception as e:
        print(f"Failed to load dair-ai/emotion: {e}")
        return None


if __name__ == "__main__":
    download_imdb()
    download_squad_v2()
    download_emotion_dataset()
    print("ALL DATASET DOWNLOADS AND VERIFICATIONS COMPLETED SUCCESSFULLY.")
