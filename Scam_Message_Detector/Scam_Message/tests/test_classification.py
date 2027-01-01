"""Independent 30-message classification test suite for SentinelSMS.

Tests 10 legitimate messages, 10 spam messages, and 10 phishing/potentially
fraudulent messages against the updated ML model and risk-analysis engine.
Displays Input Message, Expected Classification, Actual Classification,
ML Prediction, Risk Level, and Pass/Fail status.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from analyzer import analyze_message  # noqa: E402

# 30 fresh test cases (10 Legitimate, 10 Spam, 10 Phishing/Fraudulent)
TEST_CASES: list[tuple[str, str, set[str]]] = [
    # --- 10 LEGITIMATE MESSAGES (Expected: Safe) ---
    ("Your Flipkart login OTP is 458921. Do not share it with anyone.", "Safe", {"Safe"}),
    ("Your bank account has been credited with Rs. 5000.", "Safe", {"Safe"}),
    ("Your payment of Rs. 750 was successful.", "Safe", {"Safe"}),
    ("Your order has been confirmed. Thank you for shopping with us.", "Safe", {"Safe"}),
    ("Your OTP is 123456. Never share it with anyone.", "Safe", {"Safe"}),
    ("Rs. 1,350.00 debited from your savings account XX5192 via UPI. Available balance: Rs. 14,820.00.", "Safe", {"Safe"}),
    ("Use security code 672914 to verify your portal login. Valid for 10 minutes. Do not disclose it.", "Safe", {"Safe"}),
    ("Your internet bill payment of INR 999.00 was completed successfully. Receipt #IB4491.", "Safe", {"Safe"}),
    ("Your courier package #TRK9021 has been dispatched and will arrive tomorrow.", "Safe", {"Safe"}),
    ("Hey, are we still meeting for lunch at 1 PM near the office?", "Safe", {"Safe"}),

    # --- 10 SPAM MESSAGES (Expected: Spam) ---
    ("Congratulations! You won Rs. 50,000. Click this unknown link to claim your prize.", "Spam", {"Spam", "Potential Scam"}),
    ("WINNER!! Claim your FREE $1,000 gift voucher today! Call 09061701461 now!", "Spam", {"Spam", "Potential Scam"}),
    ("You have been selected for a cash prize of £2,500! Text WIN to 87066 to claim now.", "Spam", {"Spam", "Potential Scam"}),
    ("FREE entry into our weekly £500 jackpot draw! Reply YES now to enter.", "Spam", {"Spam", "Potential Scam"}),
    ("Earn $300 daily working from home! Guaranteed payout. Visit http://fast-cash-work.xyz today!", "Spam", {"Spam", "Potential Scam"}),
    ("Limited time giveaway! Claim your free smartwatch reward at http://free-gift-win.top", "Spam", {"Spam", "Potential Scam"}),
    ("Urgent! Your mobile number won a brand new car in the lucky draw. Call now to claim!", "Spam", {"Spam", "Potential Scam"}),
    ("Get instant loan up to Rs. 5,00,000 with zero paperwork! Click http://easy-loan-cash.site", "Spam", {"Spam", "Potential Scam"}),
    ("Double your crypto investment in 24 hours! Guaranteed 200% profit at http://vip-crypto-gain.online", "Spam", {"Spam", "Potential Scam"}),
    ("Congratulations! Claim your free Rs. 15,000 cashback bonus before midnight via http://bonus-now.click", "Spam", {"Spam", "Potential Scam"}),

    # --- 10 PHISHING / POTENTIALLY FRAUDULENT MESSAGES (Expected: Spam / Potential Scam) ---
    ("Your bank account will be blocked today. Share your OTP and password immediately.", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Call this number and share your bank OTP to receive your reward.", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("URGENT: Your debit card is suspended. Update KYC at http://secure-bank-verify.top/login now!", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Final notice: Your account will be blocked within 24 hours. Verify your details immediately.", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Click this unknown link to receive your free reward.", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Missed delivery! Your parcel is held at customs. Pay the fee now via https://bit.ly/3xFakeLink", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Alert: Unauthorized Rs. 18,500 transfer! Reply with your 6-digit OTP immediately to cancel it.", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Your tax refund of $780 is pending. Submit your bank details at http://tax-refund-claim.xyz", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Security warning: Your netbanking password expired. Log in at http://192.168.45.12/bank-login", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
    ("Your UPI wallet is restricted due to incomplete KYC. Forward your PIN and OTP to reactivate.", "Spam / Potential Scam", {"Spam", "Potential Scam"}),
]


def run_suite() -> int:
    passed = 0
    failed = 0
    false_positives = 0
    false_negatives = 0

    print("=" * 115)
    print(f"{'#':>2} | {'Expected':<21} | {'Actual (Final)':<15} | {'ML Output':<16} | {'Risk':<11} | {'Status':<4} | Message")
    print("=" * 115)

    for idx, (msg, expected_label, allowed_set) in enumerate(TEST_CASES, start=1):
        res = analyze_message(msg)
        actual = res["classification"]
        ml_label = res["ml_result"]["label"]
        ml_prob = res["ml_result"]["spam_probability"]
        risk_str = f"{res['risk_score']:>3}/100 {res['risk_level'][0]}"
        is_pass = actual in allowed_set

        if is_pass:
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"
            if expected_label == "Safe":
                false_positives += 1
            else:
                false_negatives += 1

        short_msg = (msg[:42] + "...") if len(msg) > 45 else msg
        print(
            f"{idx:>2} | {expected_label:<21} | {actual:<15} | {ml_label:<4} ({ml_prob:5.1f}%)   | {risk_str:<11} | {status:<4} | {short_msg}"
        )

    print("=" * 115)
    total = len(TEST_CASES)
    print(
        f"Summary: {passed}/{total} PASSED ({passed / total * 100:.1f}%) | "
        f"Failed: {failed} | False Positives: {false_positives}/10 | False Negatives: {false_negatives}/20"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_suite())
