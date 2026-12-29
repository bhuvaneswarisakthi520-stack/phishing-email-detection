"""Classify emails as 'Phishing' or 'Safe' using the trained Scikit-learn model.

Examples:
    python predict.py --subject "Urgent: Verify Account" --sender "help@paypa1.tk" --body "Click http://bit.ly/abc"
    python predict.py   (interactive mode)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from detector import predict_email, train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "models" / "phishing_model.joblib"
DEFAULT_DATA = BASE_DIR / "data" / "emails.csv"


def _load_or_train(model_path: Path):
    if model_path.is_file():
        return joblib.load(model_path)
    print("[*] No saved model found — training default model first...")
    res = train_and_evaluate(DEFAULT_DATA, save_model_path=model_path)
    return res["pipeline"]


def _print_result(result: dict) -> None:
    ind = result["indicators"]
    print("\n" + "=" * 60)
    print(f"  Prediction           : {result['label'].upper()}")
    print(f"  Confidence           : {result['confidence']:.2f}%")
    print(f"  Phishing Probability : {result['phishing_probability']:.2f}%")
    print(f"  Safe Probability     : {result['safe_probability']:.2f}%")
    print("=" * 60)

    print("\nExtracted Indicators:")
    print(f"  URLs found           : {len(ind['urls'])}")
    if ind["flagged_urls"]:
        for u in ind["flagged_urls"]:
            print(f"    ! Suspicious URL   : {u}")
    if ind["urgent_keywords"]:
        print(f"  Urgent keywords      : {', '.join(ind['urgent_keywords'])}")
    if ind["credential_keywords"]:
        print(f"  Credential keywords  : {', '.join(ind['credential_keywords'])}")
    if ind["financial_keywords"]:
        print(f"  Financial keywords   : {', '.join(ind['financial_keywords'])}")
    if ind["sender_suspicious_tld"]:
        print("  ! Sender domain uses a suspicious TLD")
    if ind["sender_brand_spoof"]:
        print("  ! Potential brand lookalike / spoofing detected")
    if ind["has_generic_greeting"]:
        print("  ! Generic greeting detected (e.g., 'Dear Customer')")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an email as Phishing or Safe.")
    parser.add_argument("--subject", help="Email subject line.")
    parser.add_argument("--sender", default="", help="Sender email address.")
    parser.add_argument("--body", help="Email body text.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to trained joblib model.")
    args = parser.parse_args()

    pipeline = _load_or_train(Path(args.model))

    if args.subject is not None or args.body is not None:
        subject = args.subject or ""
        body = args.body or ""
        sender = args.sender or ""
    else:
        print("=== Phishing Email Classifier (Interactive Mode) ===")
        sender = input("Sender email (optional): ").strip()
        subject = input("Email subject: ").strip()
        body = input("Email body: ").strip()

    result = predict_email(pipeline, subject=subject, sender=sender, body=body)
    _print_result(result)


if __name__ == "__main__":
    main()
