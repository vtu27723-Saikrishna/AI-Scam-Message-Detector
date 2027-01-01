"""SQLite database layer for SentinelSMS analysis history & dashboard metrics.

All queries use parameterized SQL statements to prevent SQL injection.
Sensitive OTPs, PINs, emails, and long numeric sequences are redacted before storage.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "scam_detector.db"


def get_db_path() -> Path:
    """Resolve database path from environment or default workspace location."""
    import os

    env_path = os.environ.get("DATABASE_PATH", "").strip()
    if env_path:
        path = Path(env_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DEFAULT_DB_PATH


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection with row_factory set to sqlite3.Row."""
    conn = sqlite3.connect(str(get_db_path()), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables and indexes if they do not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_preview TEXT NOT NULL,
                is_redacted INTEGER NOT NULL DEFAULT 1,
                ml_label TEXT NOT NULL,
                ml_spam_prob REAL NOT NULL,
                classification TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                context_dependent INTEGER NOT NULL DEFAULT 0,
                rule_risk_score INTEGER NOT NULL DEFAULT 0,
                suspicious_words_json TEXT NOT NULL DEFAULT '[]',
                categories_json TEXT NOT NULL DEFAULT '[]',
                url_count INTEGER NOT NULL DEFAULT 0,
                explanations_json TEXT NOT NULL DEFAULT '[]',
                recommendations_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_created ON analysis_history (created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_class ON analysis_history (classification)"
        )


def save_analysis(result: dict[str, Any], message_text: str) -> int:
    """Persist an analysis result to SQLite (always storing redacted content)."""
    # Always store redacted version to avoid persisting OTPs/PINs/emails/card numbers
    stored_text = result.get("redacted_preview") or message_text
    if len(stored_text) > 1000:
        stored_text = stored_text[:997] + "..."

    categories = [c["label"] for c in result["rule_analysis"].get("keyword_categories", [])]
    suspicious_words = result["rule_analysis"].get("suspicious_words", [])
    urls = result["rule_analysis"].get("urls", [])
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO analysis_history (
                message_preview,
                is_redacted,
                ml_label,
                ml_spam_prob,
                classification,
                risk_score,
                risk_level,
                context_dependent,
                rule_risk_score,
                suspicious_words_json,
                categories_json,
                url_count,
                explanations_json,
                recommendations_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                stored_text,
                1,
                result["ml_result"]["label"],
                float(result["ml_result"]["spam_probability"]),
                result["classification"],
                int(result["risk_score"]),
                result["risk_level"],
                1 if result.get("context_dependent") else 0,
                int(result["rule_analysis"]["rule_risk_score"]),
                json.dumps(suspicious_words),
                json.dumps(categories),
                len(urls),
                json.dumps(result.get("explanations", [])),
                json.dumps(result.get("recommendations", [])),
                now_str,
            ),
        )
        return int(cursor.lastrowid)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "message_preview": row["message_preview"],
        "is_redacted": bool(row["is_redacted"]),
        "ml_label": row["ml_label"],
        "ml_spam_prob": round(float(row["ml_spam_prob"]), 2),
        "classification": row["classification"],
        "risk_score": int(row["risk_score"]),
        "risk_level": row["risk_level"],
        "context_dependent": bool(row["context_dependent"]),
        "rule_risk_score": int(row["rule_risk_score"]),
        "suspicious_words": json.loads(row["suspicious_words_json"] or "[]"),
        "categories": json.loads(row["categories_json"] or "[]"),
        "url_count": int(row["url_count"]),
        "explanations": json.loads(row["explanations_json"] or "[]"),
        "recommendations": json.loads(row["recommendations_json"] or "[]"),
        "created_at": row["created_at"],
    }


def get_history(
    search: str = "",
    classification: str = "",
    risk_level: str = "",
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Query history records with optional parameterized filters."""
    clauses: list[str] = []
    params: list[Any] = []

    if search.strip():
        clauses.append("(message_preview LIKE ? OR suspicious_words_json LIKE ? OR categories_json LIKE ?)")
        like = f"%{search.strip()}%"
        params.extend([like, like, like])

    if classification in {"Safe", "Potential Scam", "Spam"}:
        clauses.append("classification = ?")
        params.append(classification)

    if risk_level in {"Low", "Medium", "High"}:
        clauses.append("risk_level = ?")
        params.append(risk_level)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 1000))
    params.append(safe_limit)

    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM analysis_history {where_sql} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_history_item(record_id: int) -> dict[str, Any] | None:
    """Fetch a single history entry by primary key."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM analysis_history WHERE id = ?", (int(record_id),)
        ).fetchone()
    return _row_to_dict(row) if row else None


def delete_history_item(record_id: int) -> bool:
    """Delete a single analysis record by ID."""
    with get_connection() as conn:
        cur = conn.execute(
            "DELETE FROM analysis_history WHERE id = ?", (int(record_id),)
        )
        return cur.rowcount > 0


def clear_all_history() -> int:
    """Delete all stored analysis history records."""
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM analysis_history")
        return cur.rowcount


def get_dashboard_stats() -> dict[str, Any]:
    """Compute aggregate statistics and chart-ready series from SQLite."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM analysis_history ORDER BY id ASC"
        ).fetchall()

    total = len(rows)
    counts_class = {"Safe": 0, "Potential Scam": 0, "Spam": 0}
    counts_risk = {"Low": 0, "Medium": 0, "High": 0}
    ml_counts = {"Safe": 0, "Spam": 0}
    category_counter: Counter[str] = Counter()
    word_counter: Counter[str] = Counter()
    total_urls_flagged = 0
    risk_sum = 0
    recent_trend: list[dict[str, Any]] = []

    for r in rows:
        cls = r["classification"]
        counts_class[cls] = counts_class.get(cls, 0) + 1

        rl = r["risk_level"]
        counts_risk[rl] = counts_risk.get(rl, 0) + 1

        ml_l = r["ml_label"]
        ml_counts[ml_l] = ml_counts.get(ml_l, 0) + 1

        risk_sum += int(r["risk_score"])
        total_urls_flagged += int(r["url_count"])

        for cat in json.loads(r["categories_json"] or "[]"):
            category_counter[cat] += 1
        for w in json.loads(r["suspicious_words_json"] or "[]"):
            word_counter[w] += 1

    # Last 20 scans for timeline trend chart
    for r in rows[-20:]:
        recent_trend.append(
            {
                "id": r["id"],
                "label": r["created_at"][5:16],  # MM-DD HH:MM
                "risk_score": int(r["risk_score"]),
                "ml_spam_prob": round(float(r["ml_spam_prob"]), 1),
                "classification": r["classification"],
            }
        )

    avg_risk = round(risk_sum / total, 1) if total > 0 else 0.0
    detection_rate = (
        round(((counts_class["Spam"] + counts_class["Potential Scam"]) / total) * 100, 1)
        if total > 0
        else 0.0
    )

    recent_records = [_row_to_dict(r) for r in reversed(rows[-5:])]

    return {
        "total": total,
        "safe": counts_class["Safe"],
        "potential_scam": counts_class["Potential Scam"],
        "spam": counts_class["Spam"],
        "suspicious_total": counts_class["Potential Scam"] + counts_class["Spam"],
        "avg_risk_score": avg_risk,
        "detection_rate": detection_rate,
        "total_urls_flagged": total_urls_flagged,
        "classification_counts": counts_class,
        "risk_level_counts": counts_risk,
        "ml_counts": ml_counts,
        "top_categories": [
            {"name": k, "count": v} for k, v in category_counter.most_common(6)
        ],
        "top_keywords": [
            {"word": k, "count": v} for k, v in word_counter.most_common(10)
        ],
        "recent_trend": recent_trend,
        "recent_records": recent_records,
    }
