"""Quality, registry consistency, app import, and chatbot tests for CompressRoute."""

import json
import os
import py_compile
import numpy as np

from app.banking_intents import (
    BANKING77_LABELS,
    INTENT_RESPONSE_MAP,
    generate_chatbot_response,
    handle_small_talk,
    keyword_match_intent,
)
from app.inference import (
    predict_with_session,
    load_manifest,
    verify_sha256,
    LOW_CONFIDENCE_THRESHOLD,
    OUT_OF_SCOPE_THRESHOLD,
)
from selector.constraint_parser import parse_constraints


class _DummyEncoding:
    def __init__(self, length: int = 8):
        self.ids = [101] + [2000] * (length - 2) + [102]
        self.attention_mask = [1] * length


class _DummyTokenizer:
    def encode(self, text: str):
        return _DummyEncoding(8)


class _DummyOrtSession:
    def run(self, output_names, inputs):
        logits = np.zeros((1, len(BANKING77_LABELS)), dtype=np.float32)
        logits[0, 41] = 4.5  # lost_or_stolen_card
        logits[0, 22] = 1.5  # compromised_card
        logits[0, 11] = 0.8  # card_arrival
        return [logits]


def test_registry_matches_variants_summary():
    """Verifies that registry.json accuracies and macro-F1 match variants_summary.json."""
    with open("benchmark/results/registry.json", "r", encoding="utf-8") as f:
        registry = json.load(f)
    with open("benchmark/results/variants_summary.json", "r", encoding="utf-8") as f:
        variants = json.load(f)

    by_id = {v["model_id"]: v for v in variants}
    assert len(registry) == 9
    for entry in registry:
        name = entry["name"]
        assert name in by_id, f"Missing {name} in variants_summary.json"
        assert entry["accuracy"] == by_id[name]["accuracy"]
        assert entry["macro_f1"] == by_id[name]["macro_f1"]


def test_chatbot_10_sample_questions():
    """Verifies chatbot returns valid intent, confidence, top-3, and reply for 10 questions."""
    sample_questions = [
        "I lost my card and need to freeze it",
        "My contactless payment is not working",
        "How long does a bank transfer take?",
        "I forgot my app passcode",
        "Why was I charged an extra fee?",
        "How do I activate my new card?",
        "My card was declined at a store",
        "I want a refund for a duplicate charge",
        "What is the exchange rate for euros?",
        "How do I verify my identity?",
    ]

    # Use real local ONNX INT8 student if present, otherwise mocked session/tokenizer
    onnx_path = "models/onnx/student_distilled_int8.onnx"
    tok_path = "models/student_distilled/tokenizer.json"
    if os.path.exists(onnx_path) and os.path.exists(tok_path):
        from app.inference import load_ort_session, load_fast_tokenizer
        sess = load_ort_session(onnx_path)
        tok = load_fast_tokenizer(tok_path)
    else:
        sess = _DummyOrtSession()
        tok = _DummyTokenizer()

    for q in sample_questions:
        res = predict_with_session(sess, tok, q, top_k=3)
        assert res["is_live"] is True
        assert res["intent_label"] in BANKING77_LABELS
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["top3"]) == 3
        assert isinstance(res["reply"], str) and len(res["reply"]) > 10


def test_all_77_intents_have_responses():
    """Verifies every Banking77 intent has a specific, safe response."""
    assert len(BANKING77_LABELS) == 77
    for lbl in BANKING77_LABELS:
        assert lbl in INTENT_RESPONSE_MAP
        assert len(generate_chatbot_response(lbl)) > 15
    assert "transfer" in INTENT_RESPONSE_MAP["transfer_timing"].lower()
    assert "balance" in INTENT_RESPONSE_MAP["balance_not_updated_after_bank_transfer"].lower()


def test_small_talk_and_confidence_thresholds():
    """Verifies small-talk handler and named confidence threshold constants."""
    assert handle_small_talk("hi") is not None
    assert handle_small_talk("Hello!") is not None
    assert handle_small_talk("thanks") is not None
    assert handle_small_talk("bye") is not None
    assert handle_small_talk("who are you?") is not None
    assert handle_small_talk("what can you do") is not None
    assert handle_small_talk("my card was declined") is None

    assert LOW_CONFIDENCE_THRESHOLD == 0.50
    assert OUT_OF_SCOPE_THRESHOLD == 0.20


def test_keyword_match_intent_fallback():
    """Verifies keyword_match_intent returns None for non-banking queries and matches banking ones."""
    assert keyword_match_intent("tell me a joke") is None
    assert keyword_match_intent("what is the weather in paris") is None
    assert keyword_match_intent("how long does a bank transfer take") == "transfer_timing"
    assert keyword_match_intent("I lost my card") == "lost_or_stolen_card"


def test_constraint_parser_cases():
    """Verifies key constraint parsing cases."""
    c1 = parse_constraints("bank chatbot, CPU only, under 25 ms")
    assert c1["hardware"] == "CPU"
    assert c1["max_latency_ms"] == 25.0

    c2 = parse_constraints("mobile edge device under 130 mb")
    assert c2["hardware"] == "Edge"
    assert c2["max_memory_mb"] == 130.0


def test_app_modules_import_and_compile():
    """Verifies all app modules compile and import without errors."""
    files = [
        "streamlit_app.py",
        "app/streamlit_app.py",
        "app/inference.py",
        "app/banking_intents.py",
        "app/database.py",
        "app/ui/recommend_tab.py",
        "app/ui/compare_tab.py",
        "app/ui/chatbot_tab.py",
        "app/ui/charts_tab.py",
        "app/ui/about_tab.py",
    ]
    for fp in files:
        py_compile.compile(fp, doraise=True)

    import app.inference  # noqa: F401
    import app.banking_intents  # noqa: F401
    import app.ui.recommend_tab  # noqa: F401
    import app.ui.compare_tab  # noqa: F401
    import app.ui.chatbot_tab  # noqa: F401
    import app.ui.charts_tab  # noqa: F401
    import app.ui.about_tab  # noqa: F401


def test_model_manifest_and_sha256(tmp_path):
    """Verifies app/model_manifest.json structure and SHA-256 verification helper."""
    manifest = load_manifest()
    assert manifest.get("repo_id") == "Dhanuskarthi/compressroute-models"
    assert "student_distilled_int8.onnx" in manifest.get("files", {})
    assert len(manifest["files"]["student_distilled_int8.onnx"]["sha256"]) == 64

    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"compressroute")
    import hashlib
    expected = hashlib.sha256(b"compressroute").hexdigest()
    assert verify_sha256(str(sample_file), expected) is True
    assert verify_sha256(str(sample_file), "0" * 64) is False
