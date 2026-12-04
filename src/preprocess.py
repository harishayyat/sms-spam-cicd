from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAP = {"ham": 0, "spam": 1}


def normalize_raw_text(text: str) -> str:
    """Clean basic encoding artifacts, HTML entities, quotes, and excess whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = cleaned.replace("\x92", "'").replace("\x91", "'")
    cleaned = cleaned.replace("‘", "'").replace("’", "'")
    cleaned = cleaned.replace("“", '"').replace("”", '"')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def load_raw_dataset(input_path: Path) -> pd.DataFrame:
    """Load tab-separated SMSSpamCollection (no header) or standard CSV dataset."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found at: {input_path}")

    # First try tab-separated format without header (matches pasted SMSSpamCollection lines)
    df = pd.read_csv(
        input_path,
        sep="\t",
        header=None,
        names=["label_raw", "text_raw"],
        encoding="utf-8",
        encoding_errors="replace",
    )

    # Fallback if the file is comma-separated with headers
    if df["text_raw"].isna().all() or len(df.columns) < 2:
        csv_df = pd.read_csv(input_path, encoding="utf-8", encoding_errors="replace")
        if {"v1", "v2"}.issubset(csv_df.columns):
            df = pd.DataFrame({"label_raw": csv_df["v1"], "text_raw": csv_df["v2"]})
        elif {"label", "text"}.issubset(csv_df.columns):
            df = pd.DataFrame({"label_raw": csv_df["label"], "text_raw": csv_df["text"]})
        else:
            raise ValueError(
                f"Unrecognized dataset format in {input_path}. Expected TSV (label<TAB>text) "
                "or CSV with (v1, v2) / (label, text)."
            )

    return df


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean labels and text, drop invalid/empty rows, and remove exact duplicates."""
    working = df.copy()
    working["label_clean"] = working["label_raw"].astype(str).str.strip().str.lower()
    working["text"] = working["text_raw"].apply(normalize_raw_text)

    working = working[working["label_clean"].isin(LABEL_MAP.keys())]
    working = working[working["text"].str.len() > 0]
    working["label"] = working["label_clean"].map(LABEL_MAP).astype(int)

    # Remove exact duplicate messages before splitting to prevent train/val/test leakage
    working = working.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return working[["text", "label"]]


def split_stratified(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split de-duplicated dataset into stratified train, validation, and test sets."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["label"],
        random_state=random_state,
    )

    val_share_of_temp = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_share_of_temp),
        stratify=temp_df["label"],
        random_state=random_state,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def run_preprocessing(
    input_path: Path = Path("data/raw/SMSSpamCollection"),
    output_dir: Path = Path("data/processed"),
    random_state: int = 42,
) -> dict[str, int]:
    """Execute full preprocessing and save train.csv, val.csv, and test.csv."""
    raw_df = load_raw_dataset(input_path)
    clean_df = preprocess_dataframe(raw_df)
    train_df, val_df, test_df = split_stratified(clean_df, random_state=random_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    return {
        "raw_rows": len(raw_df),
        "unique_clean_rows": len(clean_df),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
    }


if __name__ == "__main__":
    summary = run_preprocessing()
    print("Preprocessing complete:", summary)
