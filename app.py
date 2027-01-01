

from __future__ import annotations

import csv
import io
import os
import secrets
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
)

from analyzer import analyze_message, load_artifacts, load_model_metrics
from database.db import (
    clear_all_history,
    delete_history_item,
    get_dashboard_stats,
    get_history,
    get_history_item,
    init_db,
    save_analysis,
)

# Load optional .env file for local configuration (never committed to Git)
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MAX_MESSAGE_LENGTH = 2000

SAMPLE_MESSAGES: list[dict[str, str]] = [
    {
        "id": "safe_casual",
        "title": "Casual Safe Text",
        "badge": "Safe",
        "text": "Hello, how are you?",
    },
    {
        "id": "otp_notice",
        "title": "Protective OTP Notice",
        "badge": "Context OTP",
        "text": "Your OTP is 123456. Do not share it with anyone.",
    },
    {
        "id": "lottery_scam",
        "title": "Lottery Prize Scam",
        "badge": "Spam",
        "text": "Congratulations! You won a lottery. Claim your prize now!",
    },
    {
        "id": "bank_alert",
        "title": "Fake Bank Alert",
        "badge": "Phishing",
        "text": "Your bank account will be blocked. Verify your details immediately.",
    },
    {
        "id": "reward_link",
        "title": "Unknown Reward Link",
        "badge": "Suspicious",
        "text": "Click this unknown link to receive your free reward.",
    },
    {
        "id": "kyc_url",
        "title": "Phishing URL (KYC)",
        "badge": "High Risk",
        "text": "URGENT: Your debit card is suspended. Update KYC at http://secure-bank-verify.top/login immediately!",
    },
    {
        "id": "short_url",
        "title": "Shortened Delivery Link",
        "badge": "Suspicious URL",
        "text": "Missed delivery! Your parcel is held at customs. Pay the fee now via https://bit.ly/3xFakeLink",
    },
]


def _sanitize_csv_cell(value: Any) -> str:
    """Prevent CSV formula injection in spreadsheet apps (Excel/Sheets)."""
    text = str(value if value is not None else "")
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def create_app() -> Flask:
    """Application factory for both local development and production WSGI."""
    app = Flask(__name__)

    # Secret key loaded from environment; safe random fallback for ephemeral sessions
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB max payload

    # Initialize SQLite database schema and warm up model artifacts
    init_db()
    try:
        load_artifacts()
    except FileNotFoundError as exc:
        app.logger.warning("Model artifacts missing on startup: %s", exc)

    # ------------------------------------------------------------------
    # Security headers
    # ------------------------------------------------------------------
    @app.after_request
    def apply_security_headers(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com https://cdn.jsdelivr.net; "
            "img-src 'self' data:; "
            "connect-src 'self';"
        )
        return response

    # ------------------------------------------------------------------
    # Global template context
    # ------------------------------------------------------------------
    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "app_name": "SentinelSMS",
            "max_message_length": MAX_MESSAGE_LENGTH,
        }

    # ------------------------------------------------------------------
    # HTML Page Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        stats = get_dashboard_stats()
        metrics = load_model_metrics()
        return render_template("index.html", stats=stats, metrics=metrics, active_page="home")

    @app.route("/detect")
    def detect():
        return render_template("detect.html", samples=SAMPLE_MESSAGES, active_page="detect")

    @app.route("/dashboard")
    def dashboard():
        stats = get_dashboard_stats()
        metrics = load_model_metrics()
        return render_template("dashboard.html", stats=stats, metrics=metrics, active_page="dashboard")

    @app.route("/history")
    def history():
        search = request.args.get("search", "", type=str).strip()[:120]
        classification = request.args.get("classification", "", type=str).strip()
        risk_level = request.args.get("risk_level", "", type=str).strip()
        records = get_history(search=search, classification=classification, risk_level=risk_level)
        return render_template(
            "history.html",
            records=records,
            filters={
                "search": search,
                "classification": classification,
                "risk_level": risk_level,
            },
            active_page="history",
        )

    @app.route("/about")
    def about():
        metrics = load_model_metrics()
        return render_template("about.html", metrics=metrics, active_page="about")

    # ------------------------------------------------------------------
    # REST API Routes
    # ------------------------------------------------------------------
    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "service": "SentinelSMS"}), 200

    @app.route("/api/model-metrics")
    def api_model_metrics():
        return jsonify(load_model_metrics()), 200

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        raw_message = payload.get("message", "")
        if not isinstance(raw_message, str):
            return jsonify({"error": "Message must be a text string."}), 400

        # Remove null bytes and trim surrounding whitespace
        message = raw_message.replace("\x00", "").strip()
        if not message:
            return jsonify({"error": "Please enter an SMS message to analyze."}), 400
        if len(message) > MAX_MESSAGE_LENGTH:
            return (
                jsonify(
                    {
                        "error": f"Message is too long ({len(message)} characters). Maximum allowed is {MAX_MESSAGE_LENGTH}."
                    }
                ),
                400,
            )

        save_flag = bool(payload.get("save_history", True))

        try:
            result = analyze_message(message)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception:
            app.logger.exception("Error while analyzing message")
            return jsonify({"error": "An internal error occurred while analyzing the message."}), 500

        saved_id = None
        if save_flag:
            try:
                saved_id = save_analysis(result, message)
            except Exception:
                app.logger.exception("Failed to save analysis history")
                saved_id = None

        result["saved_id"] = saved_id
        result["saved_to_history"] = saved_id is not None
        return jsonify(result), 200

    @app.route("/api/dashboard-stats")
    def api_dashboard_stats():
        stats = get_dashboard_stats()
        metrics = load_model_metrics()
        return jsonify({"stats": stats, "model_metrics": metrics}), 200

    @app.route("/api/history", methods=["GET"])
    def api_history_list():
        search = request.args.get("search", "", type=str).strip()[:120]
        classification = request.args.get("classification", "", type=str).strip()
        risk_level = request.args.get("risk_level", "", type=str).strip()
        records = get_history(search=search, classification=classification, risk_level=risk_level)
        return jsonify({"records": records, "count": len(records)}), 200

    @app.route("/api/history/<int:record_id>", methods=["GET"])
    def api_history_detail(record_id: int):
        item = get_history_item(record_id)
        if not item:
            return jsonify({"error": "Analysis record not found."}), 404
        return jsonify(item), 200

    @app.route("/api/history/<int:record_id>", methods=["DELETE"])
    def api_history_delete(record_id: int):
        deleted = delete_history_item(record_id)
        if not deleted:
            return jsonify({"error": "Analysis record not found."}), 404
        return jsonify({"deleted": True, "id": record_id}), 200

    @app.route("/api/history", methods=["DELETE"])
    def api_history_clear():
        removed_count = clear_all_history()
        return jsonify({"cleared": True, "removed_count": removed_count}), 200

    @app.route("/api/history/export.csv")
    def api_history_export_csv():
        records = get_history(limit=1000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "ID",
                "Timestamp",
                "Message (Redacted)",
                "Final Classification",
                "Context Dependent",
                "Risk Score (0-100)",
                "Risk Level",
                "ML Label",
                "ML Spam Probability (%)",
                "Rule Risk Score",
                "URLs Flagged",
                "Suspicious Words",
                "Triggered Categories",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec["id"],
                    _sanitize_csv_cell(rec["created_at"]),
                    _sanitize_csv_cell(rec["message_preview"]),
                    _sanitize_csv_cell(rec["classification"]),
                    "Yes" if rec["context_dependent"] else "No",
                    rec["risk_score"],
                    _sanitize_csv_cell(rec["risk_level"]),
                    _sanitize_csv_cell(rec["ml_label"]),
                    rec["ml_spam_prob"],
                    rec["rule_risk_score"],
                    rec["url_count"],
                    _sanitize_csv_cell("; ".join(rec["suspicious_words"])),
                    _sanitize_csv_cell("; ".join(rec["categories"])),
                ]
            )
        return Response(
            buf.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=sentinelsms_history_report.csv"},
        )

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------
    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return render_template("404.html", active_page=""), 404

    @app.errorhandler(413)
    def payload_too_large(error):
        return jsonify({"error": "Request payload exceeds the maximum allowed size."}), 413

    @app.errorhandler(500)
    def server_error(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return jsonify({"error": "An unexpected server error occurred."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    print(f"SentinelSMS running at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)
