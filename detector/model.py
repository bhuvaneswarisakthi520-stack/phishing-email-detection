"""Scikit-learn pipeline for training, evaluating, and running phishing email detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, analyze_email_indicators, extract_email_features

LABEL_MAP = {0: "Safe", 1: "Phishing"}


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the email dataset CSV and append extracted URL/text features."""
    df = pd.read_csv(csv_path)
    required = {"subject", "sender", "body", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    df["subject"] = df["subject"].fillna("").astype(str)
    df["sender"] = df["sender"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df["text"] = df["subject"] + " " + df["body"]

    feature_rows = [
        extract_email_features(s, snd, b)
        for s, snd, b in zip(df["subject"], df["sender"], df["body"])
    ]
    feat_df = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    return pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)


def build_model_pipeline(algorithm: str = "logistic_regression") -> Pipeline:
    """Construct a Scikit-learn Pipeline combining TF-IDF text + engineered URL features."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=3000,
                    sublinear_tf=True,
                    stop_words="english",
                ),
                "text",
            ),
            ("num_features", StandardScaler(), FEATURE_NAMES),
        ]
    )

    if algorithm == "random_forest":
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000, C=1.5, random_state=42)

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def train_and_evaluate(
    csv_path: str | Path,
    algorithm: str = "logistic_regression",
    test_size: float = 0.25,
    random_state: int = 42,
    save_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train the Scikit-learn model and compute accuracy, CV score, and confusion matrix."""
    df = load_dataset(csv_path)
    X = df[["text"] + FEATURE_NAMES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    pipeline = build_model_pipeline(algorithm=algorithm)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_str = classification_report(y_test, y_pred, target_names=["Safe", "Phishing"], digits=3)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    # Refit on full dataset for production/CLI predictions after evaluation
    pipeline.fit(X, y)

    if save_model_path is not None:
        save_path = Path(save_model_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, save_path)

    return {
        "algorithm": algorithm,
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_accuracy": round(accuracy, 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std_accuracy": round(float(cv_scores.std()), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str,
        "pipeline": pipeline,
    }


def predict_email(
    pipeline: Pipeline,
    subject: str,
    sender: str,
    body: str,
) -> dict[str, Any]:
    """Classify a single email as 'Phishing' or 'Safe' with probability & indicators."""
    indicators = analyze_email_indicators(subject, sender, body)
    row = {"text": f"{subject} {body}", **indicators["features"]}
    frame = pd.DataFrame([row], columns=["text"] + FEATURE_NAMES)

    pred_int = int(pipeline.predict(frame)[0])
    label = LABEL_MAP[pred_int]
    probs = pipeline.predict_proba(frame)[0]
    phishing_prob = float(probs[1])
    safe_prob = float(probs[0])

    return {
        "label": label,
        "is_phishing": bool(pred_int == 1),
        "confidence": round(max(phishing_prob, safe_prob) * 100, 2),
        "phishing_probability": round(phishing_prob * 100, 2),
        "safe_probability": round(safe_prob * 100, 2),
        "indicators": indicators,
    }
