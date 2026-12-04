from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.features import fit_and_transform_splits, save_vectorizer


def evaluate_predictions(y_true: pd.Series, y_pred: Any) -> Dict[str, float]:
    """Compute accuracy and spam-class (1) precision, recall, and F1-score."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "spam_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "spam_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "spam_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def tune_multinomial_nb(
    X_train: Any, y_train: pd.Series, X_val: Any, y_val: pd.Series
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    """Tune smoothing parameter alpha for Multinomial Naive Bayes baseline."""
    best_model: BaseEstimator | None = None
    best_score = -1.0
    best_meta: Dict[str, Any] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for alpha in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
        clf = MultinomialNB(alpha=alpha)
        cv_f1 = float(cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1").mean())
        clf.fit(X_train, y_train)
        val_preds = clf.predict(X_val)
        val_metrics = evaluate_predictions(y_val, val_preds)

        selection_key = val_metrics["spam_f1"] + 0.01 * val_metrics["accuracy"]
        if selection_key > best_score:
            best_score = selection_key
            best_model = clf
            best_meta = {
                "model": "multinomial_nb",
                "alpha": alpha,
                "cv_5fold_spam_f1": cv_f1,
                "val_metrics": val_metrics,
            }

    assert best_model is not None
    return best_model, best_meta


def tune_logistic_regression(
    X_train: Any, y_train: pd.Series, X_val: Any, y_val: pd.Series
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    """Tune L2-regularized Logistic Regression with balanced class weights."""
    best_model: BaseEstimator | None = None
    best_score = -1.0
    best_meta: Dict[str, Any] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for c_val in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        clf = LogisticRegression(
            C=c_val,
            penalty="l2",
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        cv_f1 = float(cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1").mean())
        clf.fit(X_train, y_train)
        val_preds = clf.predict(X_val)
        val_metrics = evaluate_predictions(y_val, val_preds)

        selection_key = val_metrics["spam_f1"] + 0.01 * val_metrics["accuracy"]
        if selection_key > best_score:
            best_score = selection_key
            best_model = clf
            best_meta = {
                "model": "logistic_regression",
                "C": c_val,
                "class_weight": "balanced",
                "cv_5fold_spam_f1": cv_f1,
                "val_metrics": val_metrics,
            }

    assert best_model is not None
    return best_model, best_meta


def tune_linear_svm(
    X_train: Any, y_train: pd.Series, X_val: Any, y_val: pd.Series
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    """Tune Linear SVM with balanced class weights and probability calibration wrapper."""
    best_model: BaseEstimator | None = None
    best_score = -1.0
    best_meta: Dict[str, Any] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for c_val in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
        base_svm = LinearSVC(
            C=c_val,
            class_weight="balanced",
            random_state=42,
        )
        cv_f1 = float(cross_val_score(base_svm, X_train, y_train, cv=cv, scoring="f1").mean())
        base_svm.fit(X_train, y_train)
        val_preds = base_svm.predict(X_val)
        val_metrics = evaluate_predictions(y_val, val_preds)

        selection_key = val_metrics["spam_f1"] + 0.01 * val_metrics["accuracy"]
        if selection_key > best_score:
            best_score = selection_key
            calibrated = CalibratedClassifierCV(
                estimator=LinearSVC(C=c_val, class_weight="balanced", random_state=42),
                cv=3,
            )
            calibrated.fit(X_train, y_train)
            best_model = calibrated
            best_meta = {
                "model": "linear_svm",
                "C": c_val,
                "class_weight": "balanced",
                "cv_5fold_spam_f1": cv_f1,
                "val_metrics": val_metrics,
            }

    assert best_model is not None
    return best_model, best_meta


def run_training(
    processed_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models"),
    max_features: int = 5000,
) -> Dict[str, Any]:
    """Train and tune Multinomial NB, Logistic Regression, and Linear SVM on train/val."""
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    vectorizer, X_train, X_val, _ = fit_and_transform_splits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        max_features=max_features,
    )

    y_train = train_df["label"]
    y_val = val_df["label"]

    nb_model, nb_meta = tune_multinomial_nb(X_train, y_train, X_val, y_val)
    lr_model, lr_meta = tune_logistic_regression(X_train, y_train, X_val, y_val)
    svm_model, svm_meta = tune_linear_svm(X_train, y_train, X_val, y_val)

    models_dir.mkdir(parents=True, exist_ok=True)
    save_vectorizer(vectorizer, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(nb_model, models_dir / "multinomial_nb.joblib")
    joblib.dump(lr_model, models_dir / "logistic_regression.joblib")
    joblib.dump(svm_model, models_dir / "linear_svm.joblib")

    candidates = [nb_meta, lr_meta, svm_meta]
    best_candidate = max(
        candidates,
        key=lambda m: m["val_metrics"]["spam_f1"] + 0.01 * m["val_metrics"]["accuracy"],
    )

    summary = {
        "models": {
            "multinomial_nb": nb_meta,
            "logistic_regression": lr_meta,
            "linear_svm": svm_meta,
        },
        "selected_best_model": best_candidate["model"],
    }

    with (models_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    result = run_training()
    print(json.dumps(result, indent=2))
