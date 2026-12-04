from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.features import load_vectorizer

MIN_ACCURACY = 0.97
MIN_SPAM_F1 = 0.90


def compute_test_metrics(y_true: pd.Series, y_pred: Any) -> Dict[str, Any]:
    """Compute test accuracy, spam-class (1) metrics, and confusion matrix counts."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "spam_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "spam_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "spam_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix_2x2": [[tn, fp], [fn, tp]],
        },
    }


def check_quality_gate(
    metrics: Dict[str, Any],
    min_accuracy: float = MIN_ACCURACY,
    min_spam_f1: float = MIN_SPAM_F1,
) -> Dict[str, Any]:
    """Verify whether test accuracy and spam-class F1 meet proposal quality thresholds."""
    acc_ok = metrics["accuracy"] >= min_accuracy
    f1_ok = metrics["spam_f1"] >= min_spam_f1
    passed = bool(acc_ok and f1_ok)
    return {
        "passed": passed,
        "thresholds": {
            "min_accuracy": min_accuracy,
            "min_spam_f1": min_spam_f1,
        },
        "checks": {
            "accuracy_ok": bool(acc_ok),
            "spam_f1_ok": bool(f1_ok),
        },
    }


def run_evaluation(
    processed_dir: Path = Path("data/processed"),
    models_dir: Path = Path("models"),
) -> Dict[str, Any]:
    """Evaluate trained models once on held-out test.csv and run the quality gate."""
    test_df = pd.read_csv(processed_dir / "test.csv")
    y_test = test_df["label"]

    vectorizer = load_vectorizer(models_dir / "tfidf_vectorizer.joblib")
    X_test = vectorizer.transform(test_df["text"])

    summary_path = models_dir / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Training summary not found at: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    selected_model_name = summary["selected_best_model"]

    all_test_metrics: Dict[str, Any] = {}
    for model_name in ["multinomial_nb", "logistic_regression", "linear_svm"]:
        model_path = models_dir / f"{model_name}.joblib"
        if model_path.exists():
            clf = joblib.load(model_path)
            preds = clf.predict(X_test)
            all_test_metrics[model_name] = compute_test_metrics(y_test, preds)

    selected_metrics = all_test_metrics[selected_model_name]
    gate_result = check_quality_gate(selected_metrics)

    report = {
        "selected_model": selected_model_name,
        "test_samples": int(len(test_df)),
        "selected_model_test_metrics": selected_metrics,
        "quality_gate": gate_result,
        "all_models_test_comparison": all_test_metrics,
    }

    with (models_dir / "test_evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    eval_report = run_evaluation()
    print(json.dumps(eval_report, indent=2))
    if not eval_report["quality_gate"]["passed"]:
        print("QUALITY GATE FAILED: Model did not meet minimum accuracy/F1 thresholds.", file=sys.stderr)
        sys.exit(1)
    print("QUALITY GATE PASSED.")
