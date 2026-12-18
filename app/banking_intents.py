"""Banking77 intent labels, specific 77-intent response map, small-talk handler, and keyword fallback."""

from typing import Dict, List, Optional, Tuple
import re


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

ACCOUNT_NOTE = "Note: I cannot access your real account."

INTENT_RESPONSE_MAP: Dict[str, str] = {
    "activate_my_card": f"Open the Cards tab, select your new card, and tap Activate using the last 4 digits. {ACCOUNT_NOTE}",
    "age_limit": "You must be at least 18 years old to open a standard account. Junior accounts may be available for younger users.",
    "apple_pay_or_google_pay": f"Open the Cards tab and tap Add to Apple Wallet or Google Pay, then verify via SMS. {ACCOUNT_NOTE}",
    "atm_support": "You can use your card at any ATM showing the Visa or Mastercard logo. Check the ATM map in the app for nearby machines.",
    "automatic_top_up": f"Turn on Auto Top-Up under Add Money > Settings and choose a minimum balance threshold. {ACCOUNT_NOTE}",
    "balance_not_updated_after_bank_transfer": f"Your balance may take 1-2 business days to update after a bank transfer settles. Check Activity for pending status. {ACCOUNT_NOTE}",
    "balance_not_updated_after_cheque_or_cash_deposit": f"Cash deposits usually update within a few hours, while cheques can take 2-5 business days to clear. {ACCOUNT_NOTE}",
    "beneficiary_not_allowed": f"Some recipients or countries are restricted for compliance reasons. Check supported transfer corridors in the app. {ACCOUNT_NOTE}",
    "cancel_transfer": f"You can cancel a transfer only while it is still pending under Activity > Scheduled Transfers. Completed transfers cannot be cancelled. {ACCOUNT_NOTE}",
    "card_about_to_expire": f"A replacement card is usually sent automatically 2-4 weeks before your current card expires. Check your shipping address in Profile. {ACCOUNT_NOTE}",
    "card_acceptance": "Cards work wherever Visa or Mastercard is accepted, though some offline terminals (like planes or toll booths) may not support prepaid cards.",
    "card_arrival": f"Check your estimated delivery date in the Cards tab. If it has passed by more than 3 days, you can report the card as not arrived. {ACCOUNT_NOTE}",
    "card_delivery_estimate": "Standard card delivery takes 3-5 business days domestically and 5-10 business days internationally.",
    "card_linking": f"To link an existing card, open Cards > Link Card and enter the card number or scan it with your camera. {ACCOUNT_NOTE}",
    "card_not_working": f"Check that your card is active, not frozen, and has enough funds. Try inserting the chip with your PIN if contactless fails. {ACCOUNT_NOTE}",
    "card_payment_fee_charged": f"Foreign currency or weekend card payments can include a small fee. Open the transaction in Activity to see the fee breakdown. {ACCOUNT_NOTE}",
    "card_payment_not_recognised": f"If you do not recognize a card charge, freeze your card in the Cards tab and tap Get Help on that transaction to dispute it. {ACCOUNT_NOTE}",
    "card_payment_wrong_exchange_rate": f"Exchange rates depend on the time of settlement, and weekend payments include a markup. Choose to pay in local currency at checkout. {ACCOUNT_NOTE}",
    "card_swallowed": f"If an ATM kept your card, freeze it right away in the Cards tab and order a replacement card. {ACCOUNT_NOTE}",
    "cash_withdrawal_charge": f"ATM withdrawals above your monthly free allowance or at third-party ATMs may carry a small fee. Check your plan limits in Profile. {ACCOUNT_NOTE}",
    "cash_withdrawal_not_recognised": f"If you see an unknown ATM withdrawal, freeze your card immediately in the Cards tab and report it under Get Help. {ACCOUNT_NOTE}",
    "change_pin": f"You can view or change your card PIN under Cards > Settings > View/Change PIN, then confirm at an ATM. {ACCOUNT_NOTE}",
    "compromised_card": f"Freeze your card immediately in the Cards tab, review recent activity, and order a replacement card right away. {ACCOUNT_NOTE}",
    "contactless_not_working": f"Enable contactless payments under Cards > Security, and make one chip-and-PIN purchase first to activate tap-to-pay. {ACCOUNT_NOTE}",
    "country_support": "Check the Supported Countries list in Help to see where accounts and cards can currently be opened.",
    "declined_card_payment": f"Payments can be declined due to low balance, spending limits, or disabled online/swipe toggles in Cards > Security. {ACCOUNT_NOTE}",
    "declined_cash_withdrawal": f"Check your daily ATM withdrawal limit in Cards > Limits and make sure ATM withdrawals are enabled. {ACCOUNT_NOTE}",
    "declined_transfer": f"Transfers can be declined if recipient details are wrong, funds are insufficient, or security checks trigger. Verify details and retry. {ACCOUNT_NOTE}",
    "direct_debit_payment_not_recognised": f"Open the direct debit in your Activity tab to view the merchant name, or cancel/dispute it if unauthorized. {ACCOUNT_NOTE}",
    "disposable_card_limits": "Disposable virtual cards regenerate after each single online purchase and have a per-transaction limit for extra safety.",
    "edit_personal_details": f"Update your address, email, or phone number under Profile > Personal Details. Name changes require ID verification. {ACCOUNT_NOTE}",
    "exchange_charge": "Currency exchanges are free up to your monthly plan limit on weekdays; weekend exchanges carry a small standard fee.",
    "exchange_rate": "We use the live interbank exchange rate on weekdays. You can preview the exact rate in the app before converting.",
    "exchange_via_app": f"Tap Exchange on the Home screen, pick your source and target currencies, and confirm the conversion. {ACCOUNT_NOTE}",
    "extra_charge_on_statement": f"Extra charges can come from tips, hotel holds, or currency fees. Tap the item in Activity to see full details or request help. {ACCOUNT_NOTE}",
    "failed_transfer": f"Failed transfers automatically return funds to your account. Double-check the IBAN/routing number and recipient name before retrying. {ACCOUNT_NOTE}",
    "fiat_currency_support": "You can hold and exchange 30+ major currencies in the app. Check Accounts > Add Currency for the full supported list.",
    "get_disposable_virtual_card": f"Go to Cards > Add New > Virtual Card > Disposable to create a single-use card for safer online shopping. {ACCOUNT_NOTE}",
    "get_physical_card": f"Go to Cards > Add New > Physical Card, choose your design, and confirm your delivery address. {ACCOUNT_NOTE}",
    "getting_spare_card": f"You can order an extra physical card under Cards > Add New. Small card-issuance or shipping fees may apply. {ACCOUNT_NOTE}",
    "getting_virtual_card": f"Go to Cards > Add New > Virtual Card to create an instant virtual card for online and wallet payments. {ACCOUNT_NOTE}",
    "lost_or_stolen_card": f"Freeze your card immediately in the Cards tab and tap Report Lost or Stolen to block it and order a replacement. {ACCOUNT_NOTE}",
    "lost_or_stolen_phone": f"Log in from another device or contact support to lock your app session and freeze linked Apple/Google Pay cards. {ACCOUNT_NOTE}",
    "order_physical_card": f"Open the Cards tab, tap Order Physical Card, and verify your mailing address before confirming. {ACCOUNT_NOTE}",
    "passcode_forgotten": f"Tap Forgot Passcode on the login screen and follow the email/SMS and selfie verification steps to reset it. {ACCOUNT_NOTE}",
    "pending_card_payment": f"Pending card payments are temporary holds (for example at hotels or gas stations) and usually settle or drop off within 3-7 days. {ACCOUNT_NOTE}",
    "pending_cash_withdrawal": f"Pending ATM withdrawals clear within 1-2 days, or automatically reverse if the ATM did not dispense cash. {ACCOUNT_NOTE}",
    "pending_top_up": f"Pending top-ups usually finish within a few minutes (or 1-2 business days for bank transfers). {ACCOUNT_NOTE}",
    "pending_transfer": f"Pending transfers are waiting on bank clearing windows or security review. Most clear within 1-2 business days. {ACCOUNT_NOTE}",
    "pin_blocked": f"Unblock your PIN under Cards > Settings > Unblock PIN, or reset it after passing security verification. {ACCOUNT_NOTE}",
    "receiving_money": f"Share your account number/IBAN from Accounts > Details to receive domestic or international transfers. {ACCOUNT_NOTE}",
    "Refund_not_showing_up": f"Merchant refunds typically take 3-5 business days (up to 10 days for international merchants) to appear on your balance. {ACCOUNT_NOTE}",
    "request_refund": f"Contact the merchant first for a refund; if they refuse or fail to respond, tap the transaction in Activity > Get Help to open a dispute. {ACCOUNT_NOTE}",
    "reverted_card_payment?": f"A reverted card payment means the merchant cancelled or did not capture the authorization, so the hold returned to your balance. {ACCOUNT_NOTE}",
    "supported_cards_and_currencies": "Visa and Mastercard debit/credit cards in major currencies are supported for top-ups. Prepaid or business cards may have restrictions.",
    "terminate_account": f"Bring your balance to zero, settle pending items, and go to Profile > Account > Close Account. {ACCOUNT_NOTE}",
    "top_up_by_bank_transfer_charge": "Adding money by domestic bank transfer is usually free, though your sending bank may charge an international wire fee.",
    "top_up_by_card_charge": "Top-ups by personal debit cards in your local currency are usually free; commercial or international cards may incur a small fee.",
    "top_up_by_cash_or_cheque": "You can deposit cash at supported retail pay-points or upload cheque details where supported in your region.",
    "top_up_failed": f"Check that 3D-Secure verification completed, your card is not expired, and you have not hit daily top-up limits. {ACCOUNT_NOTE}",
    "top_up_limits": f"Daily and annual top-up limits depend on your verification level. View your current limits under Profile > Limits. {ACCOUNT_NOTE}",
    "top_up_reverted": f"A reverted top-up happens when the sending bank declines or reverses the authorization; funds return to the source card. {ACCOUNT_NOTE}",
    "topping_up_by_card": f"Tap Add Money, select Debit/Credit Card, enter the amount, and approve 3D-Secure in your card's bank app. {ACCOUNT_NOTE}",
    "transaction_charged_twice": f"Wait 24-48 hours to see if one is only a pending hold. If both settle, open one charge in Activity and tap Get Help. {ACCOUNT_NOTE}",
    "transfer_fee_charged": "Local transfers are generally free; international SWIFT transfers may incur a transparent fee shown before you send.",
    "transfer_into_account": f"Copy your local sort code/account number or IBAN from Accounts > Details and initiate a transfer from your external bank. {ACCOUNT_NOTE}",
    "transfer_not_received_by_recipient": f"Ask the recipient to check their bank statement after 1-2 business days, and download your transfer confirmation PDF from Activity. {ACCOUNT_NOTE}",
    "transfer_timing": "Domestic transfers usually arrive within a few hours to 1 business day; international transfers take 1-3 business days.",
    "unable_to_verify_identity": f"Make sure your ID is valid, well-lit, and uncropped, and that your profile name matches your document exactly. {ACCOUNT_NOTE}",
    "verify_my_identity": f"Open Profile > Verification, choose your government ID type, take a clear photo, and complete the quick selfie check. {ACCOUNT_NOTE}",
    "verify_source_of_funds": f"Upload a recent payslip, bank statement, or tax document under Profile > Verification when asked to verify source of funds. {ACCOUNT_NOTE}",
    "verify_top_up": f"To verify a top-up card, enter the small 4-digit code shown on your external card statement next to the verification charge. {ACCOUNT_NOTE}",
    "virtual_card_not_working": f"Check that your virtual card is active, not frozen, and that online payments are enabled in Cards > Settings. {ACCOUNT_NOTE}",
    "visa_or_mastercard": "We issue both Visa and Mastercard depending on your region and card tier; both are accepted worldwide.",
    "why_verify_identity": "Identity verification is required by banking regulations to keep accounts safe, prevent fraud, and unlock higher limits.",
    "wrong_amount_of_cash_received": f"Count the cash at the ATM, keep the receipt, and report the exact shortfall in Activity > Get Help so we can investigate with the ATM operator. {ACCOUNT_NOTE}",
    "wrong_exchange_rate_for_cash_withdrawal": f"Always decline 'Dynamic Currency Conversion' at foreign ATMs and choose to be charged in the local currency for the fair bank rate. {ACCOUNT_NOTE}",
}


def handle_small_talk(text: str) -> Optional[str]:
    """Handles greetings, thanks, goodbye, and bot identity questions without calling the model."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if not cleaned:
        return "Please type a banking question, or click one of the sample questions above."

    if cleaned in {"hi", "hello", "hey", "hi there", "hello there", "good morning", "good afternoon", "good evening"}:
        return "Hello! I am the CompressRoute banking demo. Ask a banking question or try one of the 3 sample questions above."
    if cleaned in {"thanks", "thank you", "thx", "thank you very much", "ty"}:
        return "You are welcome! Feel free to ask another banking question."
    if cleaned in {"bye", "goodbye", "see you", "bye bye"}:
        return "Goodbye! Thanks for trying the CompressRoute demo."
    if any(phrase in cleaned for phrase in ["who are you", "what are you"]):
        return "I am the CompressRoute demo chatbot. I classify banking questions into 77 intents using compressed ONNX models."
    if any(phrase in cleaned for phrase in ["what can you do", "help me", "how do you work"]):
        return "I can recognize 77 banking questions such as lost cards, PIN resets, bank transfers, fees, and identity checks."
    return None


def get_intent_label(intent_id: int) -> str:
    """Returns the raw Banking77 intent string for a class index."""
    if 0 <= intent_id < len(BANKING77_LABELS):
        return BANKING77_LABELS[intent_id]
    return f"unknown_intent_{intent_id}"


def format_intent_name(intent_label: str) -> str:
    """Formats a snake_case intent label into a readable title."""
    return intent_label.replace("_", " ").replace("?", "").strip().title()


def generate_chatbot_response(intent_label: str) -> str:
    """Returns the safe, specific support response for a Banking77 intent label."""
    if intent_label in INTENT_RESPONSE_MAP:
        return INTENT_RESPONSE_MAP[intent_label]
    readable = format_intent_name(intent_label)
    return (
        f"Your question matches '{readable}'. Please check the Help section in your banking app for guidance. "
        f"{ACCOUNT_NOTE}"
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
