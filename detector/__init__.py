"""Phishing Email Detection package."""

from .features import FEATURE_NAMES, extract_email_features, analyze_email_indicators
from .model import build_model_pipeline, train_and_evaluate, predict_email

__all__ = [
    "FEATURE_NAMES",
    "extract_email_features",
    "analyze_email_indicators",
    "build_model_pipeline",
    "train_and_evaluate",
    "predict_email",
]
