"""Banking77 intent labels, clean 77-intent response map, and keyword fallback matcher."""

from typing import Dict, List, Tuple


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

ACCOUNT_DISCLAIMER = "Note: I cannot access your real account."


def _build_intent_response_map() -> Dict[str, str]:
    """Builds a clean, safe response map covering all 77 Banking77 intents."""
    responses: Dict[str, str] = {}
    for raw_label in BANKING77_LABELS:
        lbl = raw_label.lower()
        if any(k in lbl for k in ["lost_or_stolen", "compromised", "card_swallowed"]):
            responses[raw_label] = (
                "Freeze your card right away in the Cards tab of your banking app and request a replacement. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        elif any(k in lbl for k in ["pin", "passcode"]):
            responses[raw_label] = (
                "You can reset, view, or unblock your PIN or passcode under Account Settings > Security. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        elif any(k in lbl for k in ["activate", "arrival", "delivery", "order_physical", "get_physical", "virtual_card", "spare_card", "card_linking", "card_about_to_expire", "disposable"]):
            responses[raw_label] = (
                "You can activate, order, or track your card delivery in the Cards tab. Physical cards usually arrive in 3-5 business days. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        elif any(k in lbl for k in ["declined", "not_working", "contactless", "apple_pay", "card_acceptance"]):
            responses[raw_label] = (
                "Check that online or contactless payments are turned on in card settings and that you have enough balance. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        elif any(k in lbl for k in ["transfer", "receiving_money", "beneficiary", "balance_not_updated"]):
            responses[raw_label] = (
                "Bank transfers usually arrive within 1-2 business days. You can check pending or failed transfers in your Activity tab. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        elif any(k in lbl for k in ["top_up", "topping_up"]):
            responses[raw_label] = (
                "You can add money using a debit card, bank transfer, or Apple/Google Pay. Check your card bank if a top-up failed. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        elif any(k in lbl for k in ["exchange", "currency", "fiat", "visa_or_mastercard", "country_support", "atm_support"]):
            responses[raw_label] = (
                "Standard interbank exchange rates apply on weekdays, with a small markup on weekends. Check Supported Currencies in the app for details."
            )
        elif any(k in lbl for k in ["refund", "charged_twice", "not_recognised", "extra_charge", "fee", "cash_withdrawal", "pending_card", "pending_cash", "reverted"]):
            responses[raw_label] = (
                "Refunds typically appear in 3-5 business days. For duplicate or unknown charges, open the transaction in your statement and select Get Help. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        elif any(k in lbl for k in ["verify", "identity", "source_of_funds", "edit_personal", "age_limit", "terminate"]):
            responses[raw_label] = (
                "To verify your identity or update your profile, open Profile > Verification and upload a clear photo of your ID. "
                f"{ACCOUNT_DISCLAIMER}"
            )
        else:
            readable = format_intent_name(raw_label)
            responses[raw_label] = (
                f"Your question matches '{readable}'. Please check the Help section in your banking app for step-by-step guidance. "
                f"{ACCOUNT_DISCLAIMER}"
            )
    return responses


def get_intent_label(intent_id: int) -> str:
    """Returns the raw Banking77 intent string for a class index."""
    if 0 <= intent_id < len(BANKING77_LABELS):
        return BANKING77_LABELS[intent_id]
    return f"unknown_intent_{intent_id}"


def format_intent_name(intent_label: str) -> str:
    """Formats a snake_case intent label into a readable title."""
    return intent_label.replace("_", " ").replace("?", "").strip().title()


INTENT_RESPONSE_MAP: Dict[str, str] = _build_intent_response_map()


def generate_chatbot_response(intent_label: str) -> str:
    """Returns the safe support response for a Banking77 intent label."""
    if intent_label in INTENT_RESPONSE_MAP:
        return INTENT_RESPONSE_MAP[intent_label]
    readable = format_intent_name(intent_label)
    return (
        f"Your question matches '{readable}'. Please check the Help section in your banking app for step-by-step guidance. "
        f"{ACCOUNT_DISCLAIMER}"
    )


# Ordered keyword rules used ONLY in demo mode when no ONNX model is loaded
KEYWORD_INTENT_RULES: List[Tuple[List[str], str]] = [
    (["lost", "stolen", "missing card"], "lost_or_stolen_card"),
    (["compromised", "hacked", "fraud", "scam"], "compromised_card"),
    (["swallowed", "ate my card"], "card_swallowed"),
    (["passcode", "password"], "passcode_forgotten"),
    (["pin blocked", "blocked pin", "locked pin"], "pin_blocked"),
    (["change pin", "reset pin", "pin"], "change_pin"),
    (["contactless", "tap to pay", "nfc"], "contactless_not_working"),
    (["apple pay", "google pay"], "apple_pay_or_google_pay"),
    (["virtual card"], "getting_virtual_card"),
    (["activate"], "activate_my_card"),
    (["arrival", "arrive", "delivered", "delivery"], "card_arrival"),
    (["declined"], "declined_card_payment"),
    (["refund"], "request_refund"),
    (["charged twice", "duplicate", "twice"], "transaction_charged_twice"),
    (["extra charge", "fee", "charged"], "extra_charge_on_statement"),
    (["exchange rate", "currency", "fx"], "exchange_rate"),
    (["cancel transfer"], "cancel_transfer"),
    (["transfer", "wire", "send money"], "transfer_timing"),
    (["top up", "top-up", "add money"], "topping_up_by_card"),
    (["verify", "identity", "id check", "kyc"], "verify_my_identity"),
    (["terminate", "close account", "delete account"], "terminate_account"),
]


def keyword_match_intent(text: str) -> str:
    """Simple keyword fallback matcher used only in demo mode when no ONNX model is available."""
    lowered = text.lower()
    for keywords, intent in KEYWORD_INTENT_RULES:
        if any(kw in lowered for kw in keywords):
            return intent
    return "card_not_working"
