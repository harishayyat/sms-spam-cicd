import pandas as pd

from src.evaluate import check_quality_gate, compute_test_metrics


def test_quality_gate_passes_when_thresholds_met():
    metrics = {"accuracy": 0.985, "spam_f1": 0.94}
    gate = check_quality_gate(metrics, min_accuracy=0.97, min_spam_f1=0.90)
    assert gate["passed"] is True
    assert gate["checks"]["accuracy_ok"] is True
    assert gate["checks"]["spam_f1_ok"] is True


def test_quality_gate_fails_when_spam_f1_too_low():
    metrics = {"accuracy": 0.98, "spam_f1": 0.85}
    gate = check_quality_gate(metrics, min_accuracy=0.97, min_spam_f1=0.90)
    assert gate["passed"] is False
    assert gate["checks"]["accuracy_ok"] is True
    assert gate["checks"]["spam_f1_ok"] is False


def test_compute_test_metrics_confusion_matrix():
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = pd.Series([0, 1, 1, 0])
    result = compute_test_metrics(y_true, y_pred)
    assert result["confusion_matrix"]["tn"] == 1
    assert result["confusion_matrix"]["fp"] == 1
    assert result["confusion_matrix"]["fn"] == 1
    assert result["confusion_matrix"]["tp"] == 1
