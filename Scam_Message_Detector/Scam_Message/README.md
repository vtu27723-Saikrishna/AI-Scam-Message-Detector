# SentinelSMS — AI-Based Scam Message Detection & Risk Analysis System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikit-learn&logoColor=white)
![SQLite](https://img.shields.io/badge/Database-SQLite3-003B57?logo=sqlite&logoColor=white)
![Bootstrap](https://img.shields.io/badge/UI-Bootstrap%205%20Dark%20Cyber-7952B3?logo=bootstrap&logoColor=white)

A complete, competition-ready **AI/ML cybersecurity web application** that detects SMS spam, phishing attempts, fake bank alerts, lottery scams, and suspicious links using a **genuinely trained Logistic Regression + TF-IDF model** paired with an independent, transparent **rule-based risk analysis engine**.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Key Features](#key-features)
4. [Technology Stack](#technology-stack)
5. [Screenshots](#screenshots)
6. [Model Evaluation Results](#model-evaluation-results)
7. [Project Folder Structure](#project-folder-structure)
8. [Windows Local Setup & Execution](#windows-local-setup--execution)
9. [Dataset Preparation](#dataset-preparation)
10. [Retraining the Model](#retraining-the-model)
11. [Deployment Guide (Render)](#deployment-guide-render)
12. [Security, Privacy & Disclaimer](#security-privacy--disclaimer)
13. [Troubleshooting](#troubleshooting)
14. [Future Enhancements](#future-enhancements)

---

## Project Overview

SentinelSMS allows users to paste any SMS message into a modern cybersecurity web interface and receive:

- **Layer 1 — Machine Learning Classification:** Safe vs. Spam prediction, calibrated probabilities, and top per-message TF-IDF feature contributions from the trained Logistic Regression classifier.
- **Layer 2 — Rule-Based Risk Analysis:** Independent detection of urgency phrases, lottery/prize lures, credential/KYC requests, bank impersonation, OTP context, and defanged phishing URLs (never opened).
- **Composite Risk Score (0–100) & Risk Level:** `Low`, `Medium`, or `High`, with final verdict (`Safe`, `Potential Scam`, or `Spam`).
- **Explainability & Safety Advice:** Plain-English explanations and tailored recommendations.

> **Important:** The ML output and rule-based indicators are intentionally separated in the UI and reports so reviewers can verify exactly what comes from the statistical model vs. heuristic checks.

---

## Problem Statement

Smishing (SMS phishing), spoofed bank alerts, fake delivery notifications, and lottery scams cause significant financial loss and identity theft every year. Basic spam filters return an opaque binary label with little context—and sometimes misclassify legitimate OTP security alerts as spam. SentinelSMS addresses this gap by combining supervised ML with transparent risk explanations, static URL inspection, and context-aware OTP handling.

---

## Key Features

- **5 Responsive Pages:** Home, Scam Message Detection, Analytics Dashboard, Analysis History, and About Project.
- **Suspicious Keyword Highlighting:** Color-coded, XSS-safe highlighting of urgency, prize, reward, verification, bank-alert, and action-lure triggers.
- **Safe Phishing Link Detector:** Extracts and defangs URLs (`hxxp://example[.]com`), flags shorteners, raw IP links, suspicious TLDs, punycode, `@` tricks, and phishing path words—without ever contacting or opening links.
- **Context-Aware OTP Handling:** Recognizes protective OTP alerts (e.g., *"Your OTP is 123456. Do not share it with anyone."*) as **context-dependent** rather than blindly labeling them as scams.
- **Interactive Analytics Dashboard:** Real-time SQLite KPIs and Chart.js visualizations (classification doughnut, risk-level bar chart, risk-score vs. ML probability trend, top triggered categories) alongside real ML evaluation plots.
- **Privacy-First SQLite History:** Automatically masks OTP codes, PINs, emails, and long numeric sequences before saving. Supports search, filtering, detail modal, delete individual record, clear all history, and CSV export.
- **One-Click Copy & Export:** Copy formatted results or download `.txt` / `.csv` analysis reports (with CSV formula-injection neutralization).
- **Sample Message Testing:** Built-in buttons for safe, OTP, lottery, fake bank, reward link, KYC phishing URL, and shortened URL test cases.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | HTML5, CSS3, JavaScript (ES6), Bootstrap 5, Bootstrap Icons, Chart.js |
| **Backend** | Python 3.10+, Flask 3, Gunicorn (production), python-dotenv |
| **Machine Learning** | Scikit-learn (`TfidfVectorizer`, `LogisticRegression`), Joblib |
| **Data & Charts** | Pandas, NumPy, Matplotlib, Seaborn |
| **Database** | SQLite3 (parameterized queries) |

---

## Screenshots

Generated ML evaluation visualizations are included in `reports/` and `static/images/`:

| Confusion Matrix | ROC Curve |
| :---: | :---: |
| ![Confusion Matrix](reports/confusion_matrix.png) | ![ROC Curve](reports/roc_curve.png) |

| Class Distribution | Top TF-IDF Features |
| :---: | :---: |
| ![Class Distribution](reports/class_distribution.png) | ![Top TF-IDF Features](reports/top_features.png) |

*(Add your own browser screenshots of Home, Detect, Dashboard, and History pages here after running locally.)*

---

## Model Evaluation Results

All metrics below are generated directly by `train_model.py` on an **80% / 20% stratified holdout test set** using the public **UCI SMS Spam Collection Dataset** combined with `dataset/modern_sms.csv` (no fabricated numbers):

- **Raw records:** 5,719 (`5,574` UCI + `145` modern transactional/phishing SMS)
- **Invalid removed:** 0
- **Duplicates removed:** 417
- **Clean unique messages:** 5,302 (`4,615` Ham / Safe, `687` Spam — `12.96%` spam)
- **Train / Test split:** 4,241 train / 1,061 test (`random_state=42`, stratified)
- **TF-IDF Vocabulary size:** 12,000 (`ngram_range=(1,2)`, `sublinear_tf=True`, `stop_words=None` to preserve negation & transactional context)
- **Classifier:** `LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000)`

| Metric | Baseline (UCI-Only + Stopwords) | Improved Model |
| --- | :---: | :---: |
| **Accuracy** | 99.13% | **99.25%** |
| **Precision (Spam)** | 96.85% | **97.78%** |
| **Recall (Spam)** | 96.09% | **96.35%** |
| **F1-Score (Spam)** | 96.47% | **97.06%** |
| **ROC-AUC** | 0.9990 | **0.9932** |
| **False Positive Rate** | 0.44% | **0.32%** (`FP=3, TN=921`) |

**Confusion Matrix (Improved Model)** (`rows = Actual [Safe, Spam]`, `cols = Predicted [Safe, Spam]`):

```text
TN = 921    FP = 3
FN = 5      TP = 132
```

Full text report: `reports/classification_report.txt`  
Machine-readable metrics: `model/model_metrics.json`
30-message independent test suite: `python tests/test_classification.py` (`30/30` passed, `0` false positives, `0` false negatives)

---

## Project Folder Structure

```text
Scam_Message_Detector/
│
├── app.py                      # Flask web server, page routes & REST API
├── analyzer.py                 # Hybrid ML + rule-based risk analysis engine
├── text_utils.py               # Shared preprocessing for training & inference
├── train_model.py              # Reproducible dataset cleaning, training & evaluation
├── requirements.txt            # Python dependencies
├── Procfile                    # Production WSGI start command
├── render.yaml                 # Render deployment blueprint
├── .env.example                # Sample environment variables
├── .gitignore                  # Git ignore rules
├── README.md                   # Documentation
│
├── dataset/
│   └── spam.csv                # UCI SMS Spam Collection dataset (UTF-8 CSV)
│
├── model/
│   ├── scam_model.pkl          # Trained Logistic Regression model (Joblib)
│   ├── tfidf_vectorizer.pkl    # Fitted TF-IDF vectorizer (Joblib)
│   └── model_metrics.json      # Real holdout evaluation metrics & top weights
│
├── database/
│   ├── __init__.py
│   └── db.py                   # SQLite schema & parameterized CRUD operations
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── detect.html
│   ├── dashboard.html
│   ├── history.html
│   ├── about.html
│   └── 404.html
│
├── static/
│   ├── css/
│   │   └── style.css           # Dark navy & electric blue cybersecurity theme
│   ├── js/
│   │   └── script.js           # Safe DOM highlighting, Chart.js & API actions
│   └── images/
│       ├── logo.svg
│       ├── confusion_matrix.png
│       ├── class_distribution.png
│       ├── roc_curve.png
│       └── top_features.png
│
├── reports/
│   ├── classification_report.txt
│   ├── evaluation_summary.json
│   ├── confusion_matrix.png
│   ├── class_distribution.png
│   ├── roc_curve.png
│   └── top_features.png
│
└── sample_messages/
    └── test_messages.txt       # Curated test SMS messages
```

---

## Windows Local Setup & Execution

Open the extracted `Scam_Message_Detector` folder in **VS Code** (or Command Prompt / PowerShell).

### 1. Create and Activate a Virtual Environment (Recommended)

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run the Application

The dataset, trained model (`model/scam_model.pkl`), and TF-IDF vectorizer (`model/tfidf_vectorizer.pkl`) are already included, so you can start immediately:

```powershell
python app.py
```

Open your browser at:

```text
http://127.0.0.1:5000
```

### 4. (Optional) Configure Environment Variables

Copy `.env.example` to `.env` and set a strong `SECRET_KEY` if desired. Never commit `.env` to GitHub.

---

## Dataset Preparation

`dataset/spam.csv` is already included (downloaded from the official **UCI Machine Learning Repository — SMS Spam Collection**).

If you ever need to re-download it manually:
1. Visit: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
2. Download and extract `SMSSpamCollection` (tab-separated file with columns `label` and `message`).
3. Convert it to UTF-8 CSV at `dataset/spam.csv` with header `label,message` (or use Kaggle's `spam.csv` with columns `v1,v2` — `train_model.py` supports both automatically).

---

## Retraining the Model

To retrain the Logistic Regression model and regenerate all reports and charts:

```powershell
python train_model.py
```

This overwrites:
- `model/scam_model.pkl`
- `model/tfidf_vectorizer.pkl`
- `model/model_metrics.json`
- `reports/*` and `static/images/*.png`

---

## Deployment Guide (Render)

1. Push the `Scam_Message_Detector` folder contents to a **public GitHub repository** (confirm `.gitignore` excludes `venv/`, `.env`, `__pycache__/`, and `database/*.db`).
2. Log in to [Render](https://render.com) and click **New → Blueprint** (or **New → Web Service**).
3. Connect your GitHub repository.
4. Render automatically detects `render.yaml`, or set manually:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 60`
   - **Health Check Path:** `/health`
   - **Environment Variables:** `SECRET_KEY` (auto-generated), `FLASK_DEBUG=false`
5. Click **Create Web Service**. Note that free-tier ephemeral filesystems reset SQLite history on restarts/redeploys.

---

## Security, Privacy & Disclaimer

- **Input validation:** Server enforces non-empty text, type checks, null-byte removal, and a 2,000-character limit.
- **SQL injection protection:** All SQLite operations use parameterized queries.
- **XSS protection:** Highlighted messages and history entries are rendered using `textContent` / `createElement` rather than raw HTML interpolation.
- **HTTP security headers:** `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, and `Content-Security-Policy`.
- **Safe URL handling:** Detected URLs are defanged and never fetched, clicked, or opened.
- **Privacy by default:** OTP codes, PINs, emails, and 6–16 digit numeric strings are masked (`[REDACTED_CODE]`, `[REDACTED_NUMBER]`, `[REDACTED_EMAIL]`) before saving to SQLite.
- **Disclaimer:** AI predictions and rule-based risk scores are decision-support estimates—**not guarantees**. No automated tool can confirm a message is 100% safe.

---

## Troubleshooting

| Issue | Solution |
| --- | --- |
| `python` not recognized | Install Python 3.10+ from python.org and check **"Add Python to PATH"**, or try `py app.py`. |
| `ModuleNotFoundError` | Activate your virtual environment and run `pip install -r requirements.txt`. |
| `Model artifacts not found` | Run `python train_model.py` from inside `Scam_Message_Detector/`. |
| Port `5000` already in use | Set another port: `$env:PORT=5050; python app.py` and open `http://127.0.0.1:5050`. |
| Charts/icons don't load | Ensure internet access is active for Bootstrap 5 / Chart.js / Bootstrap Icons CDN. |
| `gunicorn` install note on Windows | `requirements.txt` automatically skips `gunicorn` on Windows (`sys_platform != "win32"`). Local dev uses `python app.py`. |

---

## Future Enhancements

- Multilingual SMS scam detection (Hindi, Hinglish, Spanish, etc.).
- Transformer-based deep learning comparison (DistilBERT vs. Logistic Regression).
- Optional external URL reputation API integration (e.g., Google Safe Browsing / VirusTotal) with user consent.
- Browser extension or mobile companion app for real-time SMS alerts.
- Persistent PostgreSQL storage for cloud deployments.
