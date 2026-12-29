"""Unit tests for the Phishing Email Detection Model."""

from __future__ import annotations

import unittest
from pathlib import Path

from detector import analyze_email_indicators, predict_email, train_and_evaluate

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "emails.csv"


class TestFeatureExtraction(unittest.TestCase):
    def test_detects_suspicious_url_and_keywords(self) -> None:
        ind = analyze_email_indicators(
            subject="URGENT: Verify your password now",
            sender="alert@paypa1-support.tk",
            body="Dear Customer, click http://192.168.1.10/login immediately or your account is locked!",
        )
        feats = ind["features"]
        self.assertEqual(feats["ip_url_count"], 1.0)
        self.assertEqual(feats["http_insecure_url_count"], 1.0)
        self.assertEqual(feats["sender_suspicious_tld"], 1.0)
        self.assertEqual(feats["sender_brand_spoof"], 1.0)
        self.assertEqual(feats["has_generic_greeting"], 1.0)
        self.assertGreaterEqual(feats["urgent_keyword_count"], 2.0)

    def test_clean_email_has_low_risk_indicators(self) -> None:
        ind = analyze_email_indicators(
            subject="Team lunch tomorrow",
            sender="colleague@company.com",
            body="Hey, let's grab coffee and lunch around 1 PM tomorrow.",
        )
        feats = ind["features"]
        self.assertEqual(feats["url_count"], 0.0)
        self.assertEqual(feats["sender_suspicious_tld"], 0.0)
        self.assertEqual(feats["sender_brand_spoof"], 0.0)


class TestModelTrainingAndPrediction(unittest.TestCase):
    def test_model_achieves_high_accuracy_and_classifies_samples(self) -> None:
        res = train_and_evaluate(DATA_PATH, algorithm="logistic_regression")
        self.assertGreaterEqual(res["test_accuracy"], 0.85)
        self.assertGreaterEqual(res["cv_mean_accuracy"], 0.85)
        self.assertEqual(len(res["confusion_matrix"]), 2)
        self.assertEqual(len(res["confusion_matrix"][0]), 2)

        phish_pred = predict_email(
            res["pipeline"],
            subject="FINAL WARNING: Account Suspended!",
            sender="verify@arnazon-security.xyz",
            body="Confirm your password and OTP immediately at http://bit.ly/verify99 to unlock!",
        )
        self.assertEqual(phish_pred["label"], "Phishing")

        safe_pred = predict_email(
            res["pipeline"],
            subject="Project demo rescheduled to Friday",
            sender="priya@acmetech.com",
            body="Hi everyone, let's move our sprint demo to Friday at 3 PM in Conference Room A.",
        )
        self.assertEqual(safe_pred["label"], "Safe")


if __name__ == "__main__":
    unittest.main()
