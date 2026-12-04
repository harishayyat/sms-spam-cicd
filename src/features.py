from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


def clean_text_for_tfidf(text: str) -> str:
    """Normalize text for TF-IDF: lowercase, strip noise/punctuation, remove stop words."""
    if not isinstance(text, str):
        return ""
    lowered = text.lower()
    alnum_only = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    tokens = [
        tok
        for tok in alnum_only.split()
        if len(tok) > 1 and tok not in ENGLISH_STOP_WORDS
    ]
    return " ".join(tokens)


def build_vectorizer(max_features: int = 5000) -> TfidfVectorizer:
    """Create TF-IDF vectorizer with unigrams/bigrams and capped vocabulary size."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        preprocessor=clean_text_for_tfidf,
        sublinear_tf=True,
    )


def fit_and_transform_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_features: int = 5000,
) -> Tuple[TfidfVectorizer, spmatrix, spmatrix, spmatrix]:
    """Fit TF-IDF strictly on training text and transform train, val, and test splits."""
    vectorizer = build_vectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])
    X_test = vectorizer.transform(test_df["text"])
    return vectorizer, X_train, X_val, X_test


def save_vectorizer(vectorizer: TfidfVectorizer, output_path: Path) -> None:
    """Persist fitted TF-IDF vectorizer to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output_path)


def load_vectorizer(vectorizer_path: Path) -> TfidfVectorizer:
    """Load persisted TF-IDF vectorizer from disk."""
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer not found at: {vectorizer_path}")
    return joblib.load(vectorizer_path)
