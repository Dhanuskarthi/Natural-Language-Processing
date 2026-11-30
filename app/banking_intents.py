"""Banking77 intent label mapping and conversational response generator for CompressRoute Chatbot."""

from typing import List


BANKING77_LABELS: List[str] = [
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]


def get_intent_label(intent_id: int) -> str:
    """Returns the raw Banking77 intent string for a class index."""
    if 0 <= intent_id < len(BANKING77_LABELS):
        return BANKING77_LABELS[intent_id]
    return f"unknown_intent_{intent_id}"


def format_intent_name(intent_label: str) -> str:
    """Formats a snake_case intent label into a readable title."""
    return intent_label.replace("_", " ").replace("?", "").strip().title()


def generate_chatbot_response(intent_label: str) -> str:
    """Generates a helpful banking support response based on the predicted intent."""
    label = intent_label.lower()

    if any(k in label for k in ["lost_or_stolen", "compromised", "card_swallowed"]):
        return (
            "🚨 **Security Alert:** Please freeze your card immediately inside the **Cards** tab of the mobile app "
            "or tap **Report Lost/Stolen Card**. We will block unauthorized transactions right away and dispatch a replacement card."
        )
    if any(k in label for k in ["pin", "passcode"]):
        return (
            "🔐 **PIN & Passcode Help:** You can view, reset, or unblock your PIN safely under **Account Settings -> Security**. "
            "If your PIN is blocked at an ATM, select *Unblock PIN* in the app before your next withdrawal."
        )
    if any(k in label for k in ["activate", "arrival", "delivery", "order_physical", "get_physical", "virtual_card", "spare_card", "card_linking"]):
        return (
            "💳 **Card Management:** You can activate, order, or track your card delivery status under the **Cards** section. "
            "Standard physical cards arrive in 3–5 business days, while virtual cards are ready to use instantly."
        )
    if any(k in label for k in ["declined", "not_working", "contactless", "apple_pay"]):
        return (
            "🛠️ **Payment Troubleshooting:** Please check that online/contactless payments are enabled in your card security toggles "
            "and verify your available balance. If a terminal declined your card, try inserting the chip and entering your PIN."
        )
    if any(k in label for k in ["transfer", "receiving_money", "beneficiary"]):
        return (
            "💸 **Transfers & Payments:** Standard bank transfers typically settle within 1–2 business days (instant for Faster Payments/SEPA Instant). "
            "You can track pending transfers or cancel scheduled ones from your **Activity** feed."
        )
    if any(k in label for k in ["top_up", "topping_up"]):
        return (
            "💰 **Account Top-Ups:** You can top up via debit card, Apple/Google Pay, or bank transfer. "
            "If a top-up is pending or failed, please verify with your issuing bank that 3D-Secure verification completed."
        )
    if any(k in label for k in ["exchange", "currency", "fiat", "visa_or_mastercard", "country_support", "atm_support"]):
        return (
            "🌍 **Currencies & International Support:** We apply real-time interbank exchange rates on weekdays. "
            "Weekend currency conversions may include a small standard markup; you can pre-convert currencies in-app anytime."
        )
    if any(k in label for k in ["refund", "charged_twice", "not_recognised", "extra_charge", "fee", "cash_withdrawal"]):
        return (
            "🧾 **Billing & Disputes:** Refunds typically appear within 3–5 business days after merchant processing. "
            "If you see a duplicate or unrecognized transaction, select the transaction in your statement and tap **Get Help / Dispute**."
        )
    if any(k in label for k in ["verify", "identity", "source_of_funds", "edit_personal", "age_limit", "terminate"]):
        return (
            "🪪 **Account & Verification:** To verify your identity or update personal details, go to **Profile -> Verification** "
            "and upload a clear photo of your government-issued ID. Verification usually completes within minutes."
        )

    readable = format_intent_name(intent_label)
    return (
        f"🏦 **Support Assistant:** I have routed your request to the **{readable}** queue. "
        "You can check your account dashboard for live updates or connect with a specialist if you need manual review."
    )
