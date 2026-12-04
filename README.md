# Automated SMS Spam Detection with CI/CD Quality Gates

An end-to-end machine learning and DevOps pipeline for SMS spam classification built with **Python**, **scikit-learn**, **FastAPI**, **Docker**, and **Jenkins**.

## Project Architecture

1. **Data Preprocessing (`src/preprocess.py`):** Cleans raw SMS messages (`5,572` raw rows deduplicated to `5,158` unique messages) and creates stratified train, validation, and `774`-sample held-out test splits.
2. **Feature Engineering (`src/features.py`):** Fits a TF-IDF vectorizer (`1–2` n-grams, `max_features=5000`, sublinear TF, English stop-word removal) strictly on training data to prevent data leakage.
3. **Model Training & Tuning (`src/train.py`):** Tunes and compares **Multinomial Naive Bayes**, **Logistic Regression** (`balanced`), and **Linear SVM** (`balanced`, probability-calibrated) using 5-fold stratified cross-validation.
4. **Quality-Gate Evaluation (`src/evaluate.py` & `tests/test_quality_gate.py`):** Evaluates models once on the held-out test set and enforces minimum release thresholds (**Accuracy >= 0.97** and **Spam F1 >= 0.90**).
5. **Inference API & Containerization (`src/app.py`, `Dockerfile`):** Serves `/health`, `/predict`, `/docs`, and a browser UI via FastAPI and Uvicorn inside a containerized image.
6. **CI/CD Automation (`Jenkinsfile`):** Automates unit testing (`pytest`), preprocessing, training, quality-gate verification, and Docker image builds.

## Held-Out Test Results (`774` Samples)

| Model | Test Accuracy | Spam Precision | Spam Recall | Spam F1 | Quality Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial NB** (selected) | **98.06%** | **96.55%** | 87.50% | **0.9180** | PASSED |
| **Linear SVM** | 97.93% | 91.67% | **91.67%** | 0.9167 | PASSED |
| **Logistic Regression** | 97.80% | 90.72% | **91.67%** | 0.9119 | PASSED |

## Repository Structure

```text
sms-spam-cicd/
├── data/
│   └── raw/                  # Raw SMSSpamCollection dataset
├── models/                   # Saved TF-IDF vectorizer, trained models, and evaluation JSONs
├── src/
│   ├── preprocess.py         # Data cleaning and stratified splitting
│   ├── features.py           # TF-IDF feature pipeline
│   ├── train.py              # Hyperparameter tuning and model selection
│   ├── evaluate.py           # Held-out test evaluation and quality gate enforcement
│   └── app.py                # FastAPI inference service and web UI
├── tests/
│   └── test_quality_gate.py  # Pytest unit tests for metrics and quality gates
├── Dockerfile                # Container image definition
├── Jenkinsfile               # Declarative Jenkins CI/CD pipeline
└── requirements.txt          # Pinned Python dependencies
cat <<'EOF' > README.md
# Automated SMS Spam Detection with CI/CD Quality Gates

An end-to-end machine learning and DevOps pipeline for SMS spam classification built with **Python**, **scikit-learn**, **FastAPI**, **Docker**, and **Jenkins**.

## Project Architecture

1. **Data Preprocessing (`src/preprocess.py`):** Cleans raw SMS messages (`5,572` raw rows deduplicated to `5,158` unique messages) and creates stratified train, validation, and `774`-sample held-out test splits.
2. **Feature Engineering (`src/features.py`):** Fits a TF-IDF vectorizer (`1–2` n-grams, `max_features=5000`, sublinear TF, English stop-word removal) strictly on training data to prevent data leakage.
3. **Model Training & Tuning (`src/train.py`):** Tunes and compares **Multinomial Naive Bayes**, **Logistic Regression** (`balanced`), and **Linear SVM** (`balanced`, probability-calibrated) using 5-fold stratified cross-validation.
4. **Quality-Gate Evaluation (`src/evaluate.py` & `tests/test_quality_gate.py`):** Evaluates models once on the held-out test set and enforces minimum release thresholds (**Accuracy >= 0.97** and **Spam F1 >= 0.90**).
5. **Inference API & Containerization (`src/app.py`, `Dockerfile`):** Serves `/health`, `/predict`, `/docs`, and a browser UI via FastAPI and Uvicorn inside a containerized image.
6. **CI/CD Automation (`Jenkinsfile`):** Automates unit testing (`pytest`), preprocessing, training, quality-gate verification, and Docker image builds.

## Held-Out Test Results (`774` Samples)

| Model | Test Accuracy | Spam Precision | Spam Recall | Spam F1 | Quality Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial NB** (selected) | **98.06%** | **96.55%** | 87.50% | **0.9180** | PASSED |
| **Linear SVM** | 97.93% | 91.67% | **91.67%** | 0.9167 | PASSED |
| **Logistic Regression** | 97.80% | 90.72% | **91.67%** | 0.9119 | PASSED |

## Repository Structure

```text
sms-spam-cicd/
├── data/
│   └── raw/                  # Raw SMSSpamCollection dataset
├── models/                   # Saved TF-IDF vectorizer, trained models, and evaluation JSONs
├── src/
│   ├── preprocess.py         # Data cleaning and stratified splitting
│   ├── features.py           # TF-IDF feature pipeline
│   ├── train.py              # Hyperparameter tuning and model selection
│   ├── evaluate.py           # Held-out test evaluation and quality gate enforcement
│   └── app.py                # FastAPI inference service and web UI
├── tests/
│   └── test_quality_gate.py  # Pytest unit tests for metrics and quality gates
├── Dockerfile                # Container image definition
├── Jenkinsfile               # Declarative Jenkins CI/CD pipeline
└── requirements.txt          # Pinned Python dependencies
