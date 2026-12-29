# Phishing Email Detection Model

A machine learning project built with **Scikit-learn** that classifies emails as **"Phishing"** or **"Safe"** by combining **TF-IDF text vectorization** with engineered **URL, sender, keyword, and structural features**.

---

## Features

- **Balanced Email Dataset (`data/emails.csv`)** — 100 labeled emails (50 Phishing, 50 Safe) covering bank/PayPal/Amazon/Microsoft lures, crypto scams, fake delivery notices, workplace emails, newsletters, and notifications.
- **Email Feature Extraction (`detector/features.py`)** — 19 engineered numeric features including:
  - URL features: total URLs, insecure `http://`, raw IP URLs, URL shorteners (`bit.ly`, `tinyurl.com`), suspicious TLDs (`.xyz`, `.tk`, `.top`, `.click`, `.ru`), `@` symbols in URLs, multi-hyphen domains, max URL length.
  - Linguistic & behavioral features: urgency keywords, credential-harvesting terms, financial lures, exclamation marks, uppercase ratio, digit ratio, body length, word count.
  - Sender & spoofing checks: suspicious sender TLD, brand lookalike spoofing (`paypa1`, `micros0ft`, `arnazon`), generic greetings (`Dear Customer`).
- **Scikit-learn Pipeline (`detector/model.py`)** — Uses `ColumnTransformer` (`TfidfVectorizer` + `StandardScaler`) with **Logistic Regression** (default) or **Random Forest**.
- **Evaluation & Visualization (`train.py`)** — Reports **test-set accuracy**, **5-fold stratified cross-validation accuracy**, full classification report, **ASCII confusion matrix**, and saves a confusion matrix heatmap PNG (`reports/confusion_matrix.png`).
- **Interactive Predictor (`predict.py`)** — Classifies any email as **"Phishing"** or **"Safe"** with confidence percentage and lists the exact suspicious URLs/keywords detected.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train & evaluate model (generates models/phishing_model.joblib + reports/confusion_matrix.png)
python train.py

# Or train with Random Forest
python train.py --algorithm random_forest

# Classify an email directly from CLI
python predict.py \
  --sender "security@paypa1-support.tk" \
  --subject "URGENT: Verify your password now" \
  --body "Dear Customer, confirm your login at http://bit.ly/3xVerify"

# Or run interactive mode
python predict.py
```

### Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
phishing-email-detector/
├── data/
│   └── emails.csv                # Balanced labeled dataset (50 Phishing, 50 Safe)
├── detector/
│   ├── __init__.py               # Package exports
│   ├── features.py               # URL, keyword, sender & text feature extraction
│   └── model.py                  # Scikit-learn pipeline (train, evaluate, predict)
├── reports/
│   └── confusion_matrix.png      # Generated confusion matrix heatmap
├── tests/
│   └── test_detector.py          # Unit tests
├── train.py                      # Training & evaluation script
├── predict.py                    # CLI classifier (Phishing vs. Safe)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## License

MIT License — © 2026 [Bhuvaneswari Sakthi](https://github.com/bhuvaneswarisakthi520-stack)
