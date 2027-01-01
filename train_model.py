"""Training pipeline for SentinelSMS — SMS Spam Detection ML Model.

Loads the UCI SMS Spam Collection (dataset/spam.csv) combined with the modern
transactional & phishing SMS dataset (dataset/modern_sms.csv), removes invalid
and duplicate records before splitting (zero leakage), extracts TF-IDF features
(preserving negation & transactional context), trains a Logistic Regression
classifier, compares against the baseline UCI-only model, and saves all
artifacts, metrics, and evaluation charts.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from text_utils import preprocess_text

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "spam.csv"
MODERN_DATASET_PATH = BASE_DIR / "dataset" / "modern_sms.csv"
MODEL_DIR = BASE_DIR / "model"
REPORTS_DIR = BASE_DIR / "reports"
STATIC_IMAGES_DIR = BASE_DIR / "static" / "images"

MODEL_PATH = MODEL_DIR / "scam_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

# Clean light theme palette for generated plots
BG_DARK = "#ffffff"
PANEL_DARK = "#f8fafc"
GRID_COLOR = "#cbd5e1"
TEXT_COLOR = "#0f172a"
MUTED_TEXT = "#475569"
ELECTRIC_BLUE = "#2563eb"
SAFE_GREEN = "#059669"
ALERT_RED = "#dc2626"


def configure_plot_style() -> None:
    """Apply consistent cybersecurity dark theme styling to Matplotlib charts."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_DARK,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": MUTED_TEXT,
            "ytick.color": MUTED_TEXT,
            "text.color": TEXT_COLOR,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.45,
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )


def _read_sms_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file supporting both (label, message) and (v1, v2) schemas."""
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    lower_cols = {c.lower().strip(): c for c in df.columns}
    if "label" in lower_cols and "message" in lower_cols:
        return df[[lower_cols["label"], lower_cols["message"]]].rename(
            columns={lower_cols["label"]: "label", lower_cols["message"]: "message"}
        )
    if "v1" in lower_cols and "v2" in lower_cols:
        return df[[lower_cols["v1"], lower_cols["v2"]]].rename(
            columns={lower_cols["v1"]: "label", lower_cols["v2"]: "message"}
        )
    raise ValueError(
        f"Unsupported CSV columns in {path}: {list(df.columns)}. Expected ('label', 'message') or ('v1', 'v2')."
    )


def load_and_clean_dataset(primary_path: Path, modern_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Load SMS datasets, standardize columns, and remove invalid/duplicate records."""
    if not primary_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {primary_path}. Please download the UCI SMS Spam Collection "
            "dataset and save it as dataset/spam.csv with columns 'label,message'."
        )

    frames = [_read_sms_csv(primary_path)]
    modern_rows_loaded = 0
    if modern_path is not None and modern_path.exists():
        mod_df = _read_sms_csv(modern_path)
        modern_rows_loaded = len(mod_df)
        frames.append(mod_df)

    df = pd.concat(frames, ignore_index=True)
    raw_rows = len(df)

    # Drop nulls and whitespace-only entries
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()

    valid_labels = {"ham", "spam"}
    df = df[df["label"].isin(valid_labels) & (df["message"].str.len() > 0)].copy()
    after_invalid_rows = len(df)

    # Deduplicate strictly before train/test split to prevent data leakage
    df["_dedup_key"] = df["message"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"]).copy()

    df["clean_message"] = df["message"].apply(preprocess_text)
    df = df[df["clean_message"].str.len() > 0].copy()
    df["target"] = df["label"].map({"ham": 0, "spam": 1}).astype(int)
    df = df.reset_index(drop=True)

    stats = {
        "raw_rows": int(raw_rows),
        "modern_rows_added": int(modern_rows_loaded),
        "invalid_removed": int(raw_rows - after_invalid_rows),
        "duplicates_removed": int(after_invalid_rows - len(df)),
        "clean_rows": int(len(df)),
        "ham_count": int((df["target"] == 0).sum()),
        "spam_count": int((df["target"] == 1).sum()),
        "spam_ratio_pct": round(float((df["target"] == 1).mean() * 100), 2),
    }
    return df, stats


def evaluate_baseline_uci() -> dict:
    """Evaluate the original baseline configuration (UCI only + English stop words) for comparison."""
    base_df, _ = load_and_clean_dataset(DATASET_PATH, modern_path=None)
    X_tr, X_te, y_tr, y_te = train_test_split(
        base_df["clean_message"],
        base_df["target"],
        test_size=0.2,
        random_state=42,
        stratify=base_df["target"],
    )
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        stop_words="english",
    )
    clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000, random_state=42)
    X_tr_v = vec.fit_transform(X_tr)
    X_te_v = vec.transform(X_te)
    clf.fit(X_tr_v, y_tr)
    y_pred = clf.predict(X_te_v)
    y_prob = clf.predict_proba(X_te_v)[:, 1]
    cm = confusion_matrix(y_te, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "name": "Baseline (UCI-only + English Stopwords)",
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, y_prob)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def save_class_distribution_chart(df: pd.DataFrame, out_path: Path) -> None:
    """Save bar chart comparing Safe (Ham) vs Spam message counts after cleaning."""
    counts = [int((df["target"] == 0).sum()), int((df["target"] == 1).sum())]
    labels = ["Safe (Ham)", "Spam"]
    colors = [SAFE_GREEN, ALERT_RED]

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    bars = ax.bar(labels, counts, color=colors, width=0.52, edgecolor="#e2e8f0", linewidth=0.5)
    total = sum(counts)
    for bar, count in zip(bars, counts):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.025,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    ax.set_title("Cleaned Dataset Class Distribution", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Messages")
    ax.set_ylim(0, max(counts) * 1.2)
    ax.grid(axis="y", linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def save_confusion_matrix_chart(cm: np.ndarray, out_path: Path) -> None:
    """Save confusion matrix heatmap with counts and row-normalized percentages."""
    row_sums = cm.sum(axis=1, keepdims=True)
    pcts = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100

    annot = np.array(
        [[f"{cm[i, j]}\n({pcts[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
    )

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    cmap = sns.color_palette("Blues", as_cmap=True)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=cmap,
        cbar=True,
        square=True,
        linewidths=1.5,
        linecolor=BG_DARK,
        xticklabels=["Predicted Safe", "Predicted Spam"],
        yticklabels=["Actual Safe", "Actual Spam"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Holdout Test Set)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Label", labelpad=10)
    ax.set_ylabel("True Label", labelpad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def save_roc_curve_chart(y_test: pd.Series, y_prob: np.ndarray, auc_score: float, out_path: Path) -> None:
    """Save ROC curve plot with AUC score."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.plot(fpr, tpr, color=ELECTRIC_BLUE, linewidth=2.4, label=f"Logistic Regression (AUC = {auc_score:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.14, color=ELECTRIC_BLUE)
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED_TEXT, linewidth=1.2, label="Random Baseline (AUC = 0.50)")
    ax.set_title("ROC Curve — Spam Classifier", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower right", facecolor=PANEL_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def save_top_features_chart(
    vectorizer: TfidfVectorizer, model: LogisticRegression, out_path: Path, top_n: int = 12
) -> tuple[list[dict], list[dict]]:
    """Save horizontal bar chart of top TF-IDF terms pushing toward Spam vs Safe."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    spam_idx = np.argsort(coefs)[-top_n:]
    safe_idx = np.argsort(coefs)[:top_n]

    top_spam = [
        {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 3)}
        for i in reversed(spam_idx)
    ]
    top_safe = [
        {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 3)}
        for i in safe_idx
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))

    safe_terms = [d["term"] for d in reversed(top_safe)]
    safe_vals = [abs(d["weight"]) for d in reversed(top_safe)]
    axes[0].barh(safe_terms, safe_vals, color=SAFE_GREEN, alpha=0.9)
    axes[0].set_title("Top Safe (Ham) Indicators", fontsize=12, fontweight="bold", pad=10)
    axes[0].set_xlabel("|Logistic Regression Coefficient|")
    axes[0].grid(axis="x", linestyle="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    spam_terms = [d["term"] for d in reversed(top_spam)]
    spam_vals = [d["weight"] for d in reversed(top_spam)]
    axes[1].barh(spam_terms, spam_vals, color=ALERT_RED, alpha=0.9)
    axes[1].set_title("Top Spam Indicators", fontsize=12, fontweight="bold", pad=10)
    axes[1].set_xlabel("Logistic Regression Coefficient")
    axes[1].grid(axis="x", linestyle="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("Most Influential TF-IDF Features Learned by Model", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)

    return top_spam, top_safe


def train_and_evaluate() -> dict:
    """Execute full end-to-end training, baseline comparison, evaluation, and artifact generation."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    configure_plot_style()

    print("[0/5] Evaluating baseline UCI-only model for comparison...")
    baseline_metrics = evaluate_baseline_uci()
    print(
        f"      Baseline -> Acc: {baseline_metrics['accuracy']*100:.2f}% | "
        f"Prec: {baseline_metrics['precision']*100:.2f}% | "
        f"Rec: {baseline_metrics['recall']*100:.2f}% | "
        f"F1: {baseline_metrics['f1_score']*100:.2f}% | "
        f"FPR: {baseline_metrics['false_positive_rate']*100:.2f}%"
    )

    print(f"[1/5] Loading and cleaning combined datasets: {DATASET_PATH} + {MODERN_DATASET_PATH}")
    df, dataset_stats = load_and_clean_dataset(DATASET_PATH, MODERN_DATASET_PATH)
    print(
        f"      Raw rows: {dataset_stats['raw_rows']} (Modern added: {dataset_stats['modern_rows_added']}) | "
        f"Duplicates removed: {dataset_stats['duplicates_removed']} | "
        f"Clean rows: {dataset_stats['clean_rows']} "
        f"(Ham: {dataset_stats['ham_count']}, Spam: {dataset_stats['spam_count']})"
    )

    print("[2/5] Splitting data (80% train / 20% stratified test)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean_message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    print("[3/5] Fitting TF-IDF Vectorizer (context-preserving n-grams) & training Logistic Regression...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        stop_words=None,  # Keep negation & transactional context ('do not', 'never', 'credited')
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_raw)
    X_test_tfidf = vectorizer.transform(X_test_raw)

    model = LogisticRegression(
        C=4.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train_tfidf, y_train)

    cv_pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=12000,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words=None,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=4.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1_scores = cross_val_score(cv_pipeline, X_train_raw, y_train, cv=skf, scoring="f1")

    print("[4/5] Evaluating improved model on holdout test set...")
    y_pred = model.predict(X_test_tfidf)
    y_prob = model.predict_proba(X_test_tfidf)[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    cls_report_text = classification_report(
        y_test, y_pred, target_names=["Safe (Ham)", "Spam"], digits=4
    )

    print("\n--- Holdout Test Results (Improved Model) ---")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"False Positive Rate: {fpr * 100:.2f}% (FP={fp}, TN={tn})")
    print(f"5-Fold CV F1: {cv_f1_scores.mean() * 100:.2f}% (+/- {cv_f1_scores.std() * 100:.2f}%)")
    print("\nConfusion Matrix [rows=actual, cols=predicted]:")
    print(cm)
    print("\nClassification Report:")
    print(cls_report_text)

    print("[5/5] Saving updated model artifacts, reports, and charts...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    dist_chart = REPORTS_DIR / "class_distribution.png"
    cm_chart = REPORTS_DIR / "confusion_matrix.png"
    roc_chart = REPORTS_DIR / "roc_curve.png"
    feat_chart = REPORTS_DIR / "top_features.png"

    save_class_distribution_chart(df, dist_chart)
    save_confusion_matrix_chart(cm, cm_chart)
    save_roc_curve_chart(y_test, y_prob, roc_auc, roc_chart)
    top_spam_features, top_safe_features = save_top_features_chart(vectorizer, model, feat_chart)

    for chart_file in (dist_chart, cm_chart, roc_chart, feat_chart):
        shutil.copy2(chart_file, STATIC_IMAGES_DIR / chart_file.name)

    metrics_payload = {
        "model_name": "Logistic Regression + TF-IDF Vectorizer (Context-Aware)",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_source": "UCI SMS Spam Collection + Modern Transactional/Phishing SMS Corpus",
        "dataset": dataset_stats,
        "split": {
            "train_size": int(len(X_train_raw)),
            "test_size": int(len(X_test_raw)),
            "test_ratio_pct": 20,
            "stratified": True,
            "random_state": 42,
        },
        "vectorizer": {
            "type": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "max_features": 12000,
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "sublinear_tf": True,
            "stop_words": None,
        },
        "classifier": {
            "type": "LogisticRegression",
            "C": 4.0,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "false_positive_rate": round(fpr, 4),
            "cv_f1_mean": round(float(cv_f1_scores.mean()), 4),
            "cv_f1_std": round(float(cv_f1_scores.std()), 4),
        },
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": cm.tolist(),
        },
        "baseline_comparison": baseline_metrics,
        "top_spam_features": top_spam_features,
        "top_safe_features": top_safe_features,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    report_text_path = REPORTS_DIR / "classification_report.txt"
    with open(report_text_path, "w", encoding="utf-8") as f:
        f.write("SentinelSMS — Updated Model Evaluation Report\n")
        f.write("=" * 52 + "\n")
        f.write(f"Trained at     : {metrics_payload['trained_at_utc']}\n")
        f.write(f"Dataset        : {metrics_payload['dataset_source']}\n")
        f.write(f"Clean Samples  : {dataset_stats['clean_rows']} (Ham: {dataset_stats['ham_count']}, Spam: {dataset_stats['spam_count']})\n")
        f.write(f"Duplicates Drop: {dataset_stats['duplicates_removed']}\n")
        f.write(f"Train / Test   : {len(X_train_raw)} / {len(X_test_raw)}\n")
        f.write(f"TF-IDF Vocab   : {len(vectorizer.vocabulary_)} (stop_words=None)\n\n")
        f.write("Holdout Test Metrics (Improved Model)\n")
        f.write("-" * 52 + "\n")
        f.write(f"Accuracy       : {accuracy * 100:.2f}%\n")
        f.write(f"Precision      : {precision * 100:.2f}%\n")
        f.write(f"Recall         : {recall * 100:.2f}%\n")
        f.write(f"F1-Score       : {f1 * 100:.2f}%\n")
        f.write(f"ROC-AUC        : {roc_auc:.4f}\n")
        f.write(f"False Pos Rate : {fpr * 100:.2f}% (FP={fp}, TN={tn})\n")
        f.write(f"5-Fold CV F1   : {cv_f1_scores.mean() * 100:.2f}% (+/- {cv_f1_scores.std() * 100:.2f}%)\n\n")
        f.write("Baseline Comparison (UCI-only + English Stopwords)\n")
        f.write("-" * 52 + "\n")
        f.write(f"Baseline Acc   : {baseline_metrics['accuracy'] * 100:.2f}%\n")
        f.write(f"Baseline Prec  : {baseline_metrics['precision'] * 100:.2f}%\n")
        f.write(f"Baseline Rec   : {baseline_metrics['recall'] * 100:.2f}%\n")
        f.write(f"Baseline F1    : {baseline_metrics['f1_score'] * 100:.2f}%\n")
        f.write(f"Baseline FPR   : {baseline_metrics['false_positive_rate'] * 100:.2f}%\n\n")
        f.write("Confusion Matrix [rows=Actual (Safe, Spam), cols=Predicted (Safe, Spam)]\n")
        f.write(f"TN={tn}  FP={fp}\nFN={fn}  TP={tp}\n\n")
        f.write("Detailed Classification Report\n")
        f.write("-" * 52 + "\n")
        f.write(cls_report_text)

    print(f"Saved model     -> {MODEL_PATH}")
    print(f"Saved vectorizer-> {VECTORIZER_PATH}")
    print(f"Saved metrics   -> {METRICS_PATH}")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
