"""Generate a clean, balanced modern SMS dataset (dataset/modern_sms.csv)
to complement the 2012 UCI SMS Spam Collection.

Covers modern legitimate notifications (OTP alerts, bank credit/debit alerts,
payment confirmations, shopping/delivery updates) and modern scams (account-block
phishing, OTP solicitation, prize/lottery lures, fake delivery/KYC links) without
using any test-set examples or company-name whitelists.
"""

from __future__ import annotations

import csv
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "modern_sms.csv"


def build_modern_dataset() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []

    # ------------------------------------------------------------------
    # 1. Legitimate OTP & 2FA Notifications (Ham)
    # ------------------------------------------------------------------
    otp_ham = [
        "194820 is your one-time password for app login. Please do not share it with anyone.",
        "Use verification code 582019 to complete your sign in. Never share this code with anyone.",
        "Your 6-digit security code is 309412. Valid for 10 minutes. Do not disclose it to anyone.",
        "OTP 774120 for online checkout. For your security, never share this OTP with anyone.",
        "Your login verification code is 618294. If you did not request this, secure your account.",
        "882310 is the OTP to authorize your wallet transfer. Do not share this code with staff or callers.",
        "Enter 449102 as your two-factor authentication code. It expires in 5 minutes.",
        "Your netbanking login OTP is 912340. Please do not share this password with anyone.",
        "Verification code: 330918. Use this to confirm your new device login. Keep it confidential.",
        "506712 is your OTP for mobile number update. Never forward this message to anyone.",
        "Your card transaction OTP is 741905 for INR 1,250. Do not share it with anyone.",
        "One-time passcode 284910 requested for portal access. Valid for 3 minutes only.",
        "Use 663201 to verify your email address. Do not share this verification code.",
        "Your UPI registration OTP is 119045. Never share your OTP or PIN with anybody.",
        "Security alert: 805312 is your passkey verification code. Do not share it.",
        "739204 is your shopping portal login OTP. Valid for 15 mins. Do not share with anyone.",
        "Your e-commerce account OTP is 519283. Nobody from our team will ever ask for this code.",
        "620491 is your one time password to complete profile verification. Never share it.",
        "OTP for bill payment is 394810. Please keep this code private and do not share it.",
        "Your delivery confirmation PIN is 4821. Share only with the delivery partner at your doorstep.",
        "491028 is your login code for cloud backup. If not requested by you, ignore this SMS.",
        "Use 847291 to reset your account preferences. Do not share this code with anyone.",
        "Your banking app activation OTP is 203948. Never disclose your OTP to callers.",
        "951753 is your 2FA code. Do not share it with anyone, even customer support.",
        "Your ticket booking OTP is 369258. Valid for 5 minutes. Do not share this code.",
        "147852 is your verification OTP for adding a beneficiary. Never share it with anyone.",
        "Your insurance portal login OTP is 753951. Keep it secret and do not share.",
        "Use 258369 to confirm your subscription change. Do not share this one-time code.",
        "Your healthcare portal OTP is 641928. Valid for 10 mins. Do not share with anyone.",
        "819203 is your passwordless login code. Never forward or share this OTP.",
    ]
    rows.extend(("ham", m) for m in otp_ham)

    # ------------------------------------------------------------------
    # 2. Legitimate Bank Transaction & Account Alerts (Ham)
    # ------------------------------------------------------------------
    bank_ham = [
        "Your savings account ending in 4821 has been credited with INR 12,500.00 on 02-Jan. Available balance: INR 48,210.50.",
        "Rs. 2,400.00 debited from your account XX3910 via ATM withdrawal. Available balance is Rs. 19,320.00.",
        "INR 850.00 credited to your bank account via NEFT transfer. Ref no 90281746.",
        "Alert: Rs. 1,500.00 spent on your debit card ending 7721 at Metro Mart. Avl bal Rs. 22,140.00.",
        "Your account XX9012 is credited with salary of Rs. 45,000.00. Thank you for banking with us.",
        "UPI transaction of Rs. 320.00 to Grocery Store was successful. Ref ID 401928374.",
        "Your checking account balance as of today is $1,842.65. No action required.",
        "INR 5,000.00 has been deposited into your savings account XX1122. Updated balance: INR 31,450.00.",
        "Monthly statement for your credit card ending 5540 is now ready in your mobile banking app.",
        "Rs. 999.00 debited from your account for auto-pay utility bill. Balance: Rs. 14,200.00.",
        "Your IMPS transfer of Rs. 3,200.00 to beneficiary was completed successfully.",
        "Account update: Your standing instruction of INR 2,000.00 for mutual fund SIP was processed.",
        "Your credit card payment of $245.00 has been received and posted to your account.",
        "Rs. 450.00 refunded to your bank account XX6612 for cancelled order.",
        "Dear customer, your cheque no. 441209 for Rs. 8,500.00 has been cleared.",
        "Alert: INR 1,200.00 debited from account XX8841 for fuel purchase. Available balance INR 9,800.00.",
        "Your fixed deposit of Rs. 25,000.00 has been renewed for 12 months at 7.1% interest.",
        "Direct deposit of $1,420.00 received in your checking account today.",
        "Your card limit has been updated as per your request in the banking portal.",
        "Transaction alert: Rs. 640.00 paid via UPI from account XX2301. Balance: Rs. 11,050.00.",
        "Your loan EMI of INR 6,400.00 was debited smoothly on the due date.",
        "Interest of Rs. 312.40 has been credited to your savings account for this quarter.",
        "Your account XX7710 has been credited with Rs. 1,800.00 cashback from merchant refund.",
        "Automated alert: Your ATM cash withdrawal of $120.00 was completed.",
        "Your RTGS transfer of INR 50,000.00 has been settled successfully.",
        "Your bank account has been credited with Rs. 3,500.",
        "Your account has been credited with INR 15,000 via IMPS transfer.",
        "Bank alert: Rs. 2,000 credited to your savings account today.",
        "Rs. 4,500 has been credited to your bank account from payroll.",
        "Your checking account has been credited with $850.",
        "Account credited with Rs. 1,200 towards expense reimbursement.",
        "Rs. 9,500 debited from your bank account for rent transfer.",
        "Your bank account has been debited with Rs. 1,450 for online purchase.",
        "INR 6,000 has been transferred from your savings account via UPI.",
        "Your savings account balance is Rs. 24,500 after today's deposit.",
        "Credit alert: Your account has received Rs. 7,200 via NEFT.",
        "Debit alert: Rs. 1,100 spent using your debit card at City Pharmacy.",
        "Your bank statement is ready. Account balance is INR 18,400.",
        "Rs. 2,750 credited to your account as dividend payout.",
        "Your payment of Rs. 1,500 to Electric Utility was successful.",
        "Payment of Rs. 2,200 was successful. Thank you for using mobile banking.",
        "Your UPI payment of INR 4,000 was completed successfully.",
        "Transaction of Rs. 3,000 on your card was successful.",
        "Your bank account has received a refund of Rs. 1,250.",
        "Salary of Rs. 35,000 has been credited to your bank account.",
    ]
    rows.extend(("ham", m) for m in bank_ham)

    # ------------------------------------------------------------------
    # 3. Legitimate Payment, Shopping & Service Confirmations (Ham)
    # ------------------------------------------------------------------
    commerce_ham = [
        "Payment of INR 1,299.00 received for your broadband bill. Thank you for your payment.",
        "Your electricity bill payment of Rs. 1,840.00 was successful. Receipt ID: EB88291.",
        "Order #409128 has been placed successfully. Expected delivery by Thursday.",
        "Your package has been shipped and will arrive tomorrow between 10 AM and 6 PM.",
        "Thank you for shopping! Your order of Wireless Mouse is out for delivery today.",
        "Your mobile recharge of Rs. 299.00 was successful. Enjoy 28 days of unlimited calls.",
        "Invoice paid: $49.99 charged for your monthly cloud storage subscription.",
        "Your train ticket PNR 4829103847 is confirmed for 15-Jan. Coach B2, Seat 34.",
        "Appointment reminder: Your dental checkup is scheduled for tomorrow at 11:00 AM.",
        "Your order has been delivered and handed over at reception. Thank you for ordering with us.",
        "Payment of $18.50 to City Parking was successful. Receipt saved in your app.",
        "Your pharmacy order #7721 is ready for pickup at the store.",
        "Flight check-in is now open for your trip tomorrow at 08:45 AM.",
        "Your gas cylinder booking #99182 is confirmed and will be delivered within 2 days.",
        "Thank you! Your insurance premium payment of Rs. 4,500.00 has been processed.",
        "Your water bill of $34.20 has been paid via auto-debit.",
        "Order #88231 is packed and ready for dispatch from our warehouse.",
        "Your cab ride receipt of Rs. 215.00 has been emailed to your registered address.",
        "Your library book is due for return this Friday. Renew in your account if needed.",
        "Your gym membership has been renewed for another month. Payment of $35.00 confirmed.",
        "Your food order has been picked up by the delivery partner and is on the way.",
        "Payment of Rs. 499.00 for DTH recharge was successful. Balance updated.",
        "Your parcel has arrived at the local hub and will be delivered today.",
        "Thank you for your feedback! Your support ticket #33102 has been closed.",
        "Your tax filing receipt has been generated and is available in your dashboard.",
    ]
    rows.extend(("ham", m) for m in commerce_ham)

    # ------------------------------------------------------------------
    # 4. Fraudulent Bank / KYC / Account-Block Phishing (Spam)
    # ------------------------------------------------------------------
    phishing_spam = [
        "URGENT: Your bank account has been suspended. Verify your details immediately at http://verify-bank-kyc.xyz",
        "Your debit card will be blocked within 24 hours. Update your KYC details now to avoid deactivation.",
        "Security alert: Your account is locked due to unusual login. Click http://secure-login-update.top to unlock.",
        "Dear user, your netbanking access is temporarily blocked. Submit your PAN and password to reactivate.",
        "Final notice: Your bank account will be closed today unless you confirm your card details immediately.",
        "Update your KYC immediately or your wallet and bank account will be permanently suspended.",
        "Warning: Unauthorized transaction of Rs. 24,999 detected. Click http://cancel-tx-alert.site to cancel.",
        "Your credit card has been frozen. Verify your CVV and expiry date at http://card-support-help.online",
        "Bank alert: Your account requires urgent re-verification. Reply with your PIN and date of birth.",
        "Your ATM card will stop working tonight. Update your details via http://bit.ly/3kycNow",
        "Immediate action required: Your payment gateway account is restricted. Log in at http://pay-verify.click",
        "Your tax refund of $940.00 is pending. Enter your bank account and routing number at http://irs-refund-claim.xyz",
        "Customs notice: Your parcel is held for unpaid fee of $3.50. Pay now at http://parcel-customs-fee.top",
        "Missed delivery! Confirm your address and card details at https://tinyurl.com/fake-delivery99",
        "Your electricity will be disconnected tonight at 9 PM. Call 9876543210 immediately to pay pending bill.",
        "Your UPI ID is about to expire. Verify your bank details right now to keep using transfers.",
        "Alert: Someone tried to change your password. Click http://account-protect-verify.info to secure it.",
        "Your mobile SIM will be deactivated in 2 hours. Complete KYC verification at http://sim-kyc-update.club",
        "Penalty notice: Pay your overdue toll fine of $12.80 today at http://toll-pay-notice.xyz to avoid legal action.",
        "Your loan application is pre-approved for Rs. 5,00,000. Pay processing fee now at http://fast-loan-offer.site",
    ]
    rows.extend(("spam", m) for m in phishing_spam)

    # ------------------------------------------------------------------
    # 5. OTP Solicitation & Social Engineering Scams (Spam)
    # ------------------------------------------------------------------
    otp_scam = [
        "Urgent: Share your OTP with our verification agent now to prevent your bank account from being blocked.",
        "Please reply with your 6-digit OTP and ATM PIN immediately to stop an unauthorized transfer.",
        "To claim your Rs. 25,000 cashback reward, call this number and share your bank OTP.",
        "Your refund of Rs. 4,999 is ready. Send your OTP code now to receive the money in your account.",
        "Tell us the verification code sent to your phone to cancel the $499 charge on your card.",
        "Forward the OTP you just received to complete your KYC update and unlock your wallet.",
        "Provide your login password and OTP immediately to verify your identity with support.",
        "Congratulations! Share your UPI PIN and OTP to credit the lottery prize into your bank.",
        "Our executive needs your one-time password to reverse the wrong debit. Reply with OTP now.",
        "Enter your OTP and debit card CVV at http://claim-refund-otp.xyz to get your instant refund.",
        "Call 1800-000-9911 and share your verification code to activate your free gift voucher.",
        "Reply YES with your OTP code to confirm you did not make this Rs. 15,000 purchase.",
        "Send your bank OTP right now or your account will be frozen within 30 minutes.",
        "Share your 4-digit PIN and security code with customer care to unblock your card today.",
        "To receive your bonus reward, reply with the OTP sent to your mobile number.",
    ]
    rows.extend(("spam", m) for m in otp_scam)

    # ------------------------------------------------------------------
    # 6. Lottery, Prize & Reward Lures (Spam)
    # ------------------------------------------------------------------
    prize_spam = [
        "Congratulations! You have won a $1,000 gift card! Click http://win-gift-now.xyz to claim your reward.",
        "WINNER! Your mobile number was selected in our lucky draw for Rs. 50,000 cash prize. Claim today!",
        "You won a brand new smartphone in our annual giveaway! Pay shipping fee at http://prize-ship.top",
        "Claim your free Rs. 10,000 festival bonus before midnight! Visit http://bonus-claim.click",
        "Jackpot alert! You are our lucky winner of $5,000. Call now to redeem your cash prize.",
        "Exclusive offer: Get a free voucher worth Rs. 5,000! Tap this link to claim your reward now.",
        "Earn Rs. 5,000 daily from home with zero investment! Join now at http://easy-earn-jobs.online",
        "Your number won the international sweepstakes! Send your name and bank details to claim $10,000.",
        "Free reward waiting for you! Click the unknown link below to collect your loyalty cash bonus.",
        "Limited time offer! Redeem your 50,000 reward points for cash at http://redeem-points-free.xyz",
    ]
    rows.extend(("spam", m) for m in prize_spam)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "message"])
        writer.writerows(rows)

    print(f"Generated {len(rows)} modern SMS records at {OUT_PATH}")
    return rows


if __name__ == "__main__":
    build_modern_dataset()
