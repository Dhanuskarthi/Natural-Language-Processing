"""Lightweight ONNX + Hugging Face tokenizers inference engine for CompressRoute.

Uses only `onnxruntime`, `tokenizers`, `huggingface_hub`, and `numpy` (no `torch` or `transformers`)
so Streamlit Community Cloud builds stay small and fast.
"""

from typing import Dict, Any, List, Optional, Tuple
import hashlib
import json
import os
import re
import time
import unicodedata
import numpy as np
import onnxruntime as ort

from app.banking_intents import (
    get_intent_label,
    format_intent_name,
    generate_chatbot_response,
    keyword_match_intent,
)

LOW_CONFIDENCE_THRESHOLD = 0.50
OUT_OF_SCOPE_THRESHOLD = 0.20


MODEL_FILE_MAP: Dict[str, Dict[str, str]] = {
    "teacher_bert_onnx_fp32": {
        "onnx": "models/onnx/teacher_bert_fp32.onnx",
        "hf_onnx": "teacher_bert_fp32.onnx",
        "tok_dir": "models/teacher_bert",
        "hf_tok": "teacher_bert/tokenizer.json",
    },
    "teacher_bert_onnx_int8": {
        "onnx": "models/onnx/teacher_bert_int8.onnx",
        "hf_onnx": "teacher_bert_int8.onnx",
        "tok_dir": "models/teacher_bert",
        "hf_tok": "teacher_bert/tokenizer.json",
    },
    "baseline_distilbert_onnx_fp32": {
        "onnx": "models/onnx/baseline_distilbert_fp32.onnx",
        "hf_onnx": "baseline_distilbert_fp32.onnx",
        "tok_dir": "models/baseline_distilbert",
        "hf_tok": "baseline_distilbert/tokenizer.json",
    },
    "baseline_distilbert_onnx_int8": {
        "onnx": "models/onnx/baseline_distilbert_int8.onnx",
        "hf_onnx": "baseline_distilbert_int8.onnx",
        "tok_dir": "models/baseline_distilbert",
        "hf_tok": "baseline_distilbert/tokenizer.json",
    },
    "student_distilled_onnx_fp32": {
        "onnx": "models/onnx/student_distilled_fp32.onnx",
        "hf_onnx": "student_distilled_fp32.onnx",
        "tok_dir": "models/student_distilled",
        "hf_tok": "student_distilled/tokenizer.json",
    },
    "student_distilled_onnx_int8": {
        "onnx": "models/onnx/student_distilled_int8.onnx",
        "hf_onnx": "student_distilled_int8.onnx",
        "tok_dir": "models/student_distilled",
        "hf_tok": "student_distilled/tokenizer.json",
    },
}


MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "model_manifest.json")


def load_manifest(manifest_path: str = MANIFEST_PATH) -> Dict[str, Any]:
    """Loads the SHA-256 model manifest if present."""
    if not os.path.exists(manifest_path):
        return {"files": {}}
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_sha256(file_path: str, expected_sha256: str) -> bool:
    """Verifies a file's SHA-256 checksum against the expected hex digest."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.lower()


def resolve_model_paths(
    model_name: str,
    models_dir: str = "models",
    hf_repo_id: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Resolves local ONNX and tokenizer.json paths, downloading from Hugging Face Hub if configured."""
    spec = MODEL_FILE_MAP.get(model_name)
    if spec is None:
        return None, None, f"Model '{model_name}' does not have an ONNX export configured."

    onnx_rel = spec["onnx"].replace("models/", "", 1)
    local_onnx = os.path.join(models_dir, onnx_rel)

    tok_rel = spec["tok_dir"].replace("models/", "", 1)
    local_tok = os.path.join(models_dir, tok_rel, "tokenizer.json")

    if os.path.exists(local_onnx) and os.path.exists(local_tok):
        return local_onnx, local_tok, None

    repo_id = hf_repo_id or os.environ.get("HF_REPO_ID")
    token = hf_token or os.environ.get("HF_TOKEN")

    if not repo_id:
        return None, None, "Local ONNX model not found and HF_REPO_ID is not set."

    try:
        from huggingface_hub import hf_hub_download

        onnx_path = local_onnx if os.path.exists(local_onnx) else hf_hub_download(
            repo_id=repo_id,
            filename=spec["hf_onnx"],
            token=token,
        )
        tok_path = local_tok if os.path.exists(local_tok) else hf_hub_download(
            repo_id=repo_id,
            filename=spec["hf_tok"],
            token=token,
        )

        # Verify SHA-256 against app/model_manifest.json when checksums are listed
        manifest_files = load_manifest().get("files", {})
        for hf_key, local_file in [(spec["hf_onnx"], onnx_path), (spec["hf_tok"], tok_path)]:
            expected = manifest_files.get(hf_key, {}).get("sha256")
            if expected and not verify_sha256(local_file, expected):
                return None, None, f"SHA-256 checksum mismatch for {hf_key}."

        return onnx_path, tok_path, None
    except Exception as exc:
        return None, None, f"Hugging Face Hub download failed: {exc}"


def load_ort_session(onnx_path: str, num_threads: int = 4) -> ort.InferenceSession:
    """Loads an ONNX Runtime CPU inference session."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    return ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])


class SimpleWordPieceTokenizer:
    """Pure-Python BERT WordPiece tokenizer reading `tokenizer.json` directly.

    Used automatically when `tokenizers` lacks `.encode()` (e.g., Python 3.14 builds).
    """

    def __init__(self, tok_json_path: str, max_length: int = 64):
        with open(tok_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.max_length = max_length

    @staticmethod
    def _clean(text: str) -> str:
        text = text.lower()
        text = unicodedata.normalize("NFD", text)
        return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")

    def _wordpiece(self, word: str) -> List[int]:
        if word in self.vocab:
            return [self.vocab[word]]
        tokens: List[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            cur = None
            while start < end:
                sub = word[start:end] if start == 0 else "##" + word[start:end]
                if sub in self.vocab:
                    cur = self.vocab[sub]
                    break
                end -= 1
            if cur is None:
                return [self.unk_id]
            tokens.append(cur)
            start = end
        return tokens

    def encode(self, text: str):
        ids = [self.cls_id]
        for w in re.findall(r"\w+|[^\w\s]", self._clean(text), re.UNICODE):
            ids.extend(self._wordpiece(w))
        if len(ids) > self.max_length - 1:
            ids = ids[: self.max_length - 1]
        ids.append(self.sep_id)

        class _Enc:
            pass

        enc = _Enc()
        enc.ids = ids
        enc.attention_mask = [1] * len(ids)
        return enc


def load_fast_tokenizer(tok_path: str):
    """Loads `tokenizers.Tokenizer` if functional, falling back to `SimpleWordPieceTokenizer`."""
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tok_path)
        if hasattr(tok, "encode"):
            if hasattr(tok, "enable_truncation"):
                tok.enable_truncation(max_length=64)
            if hasattr(tok, "enable_padding"):
                tok.enable_padding(pad_id=0, pad_token="[PAD]")
            return tok
    except Exception:
        pass
    return SimpleWordPieceTokenizer(tok_path, max_length=64)


def predict_with_session(
    session: Any,
    tokenizer: Any,
    text: str,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Tokenizes text, runs ONNX inference, applies softmax, and returns top-k Banking77 intents."""
    enc = tokenizer.encode(text)
    ids = list(enc.ids)
    mask = list(enc.attention_mask)
    if len(ids) > 64:
        ids = ids[:63] + [102]
        mask = mask[:64]

    input_ids = np.array([ids], dtype=np.int64)
    attention_mask = np.array([mask], dtype=np.int64)

    t0 = time.perf_counter()
    logits = session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0][0]
    lat_ms = (time.perf_counter() - t0) * 1000.0

    # Numerically stable softmax
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    top_indices = np.argsort(probs)[::-1][:top_k]
    top_preds: List[Dict[str, Any]] = []
    for idx in top_indices:
        idx_int = int(idx)
        raw_lbl = get_intent_label(idx_int)
        top_preds.append({
            "intent_id": idx_int,
            "intent_label": raw_lbl,
            "readable_name": format_intent_name(raw_lbl),
            "confidence": float(probs[idx_int]),
        })

    best = top_preds[0]
    return {
        "is_live": True,
        "mode": "live",
        "intent_id": best["intent_id"],
        "intent_label": best["intent_label"],
        "readable_name": best["readable_name"],
        "confidence": best["confidence"],
        "latency_ms": round(lat_ms, 2),
        "top3": top_preds,
        "reply": generate_chatbot_response(best["intent_label"]),
        "error": None,
    }


def demo_fallback_prediction(
    model_entry: Dict[str, Any],
    text: str,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Honest fallback using keyword matching when no ONNX model is loaded. Never fakes confidence."""
    matched_label = keyword_match_intent(text)
    p50_lat = model_entry.get("latency_ms", {}).get("bs1", {}).get("p50", None)
    if matched_label is None:
        return {
            "is_live": False,
            "mode": "demo mode (no model loaded)",
            "intent_id": None,
            "intent_label": None,
            "readable_name": None,
            "confidence": None,
            "latency_ms": p50_lat,
            "top3": [],
            "reply": "I can only help with banking questions.",
            "error": reason,
        }
    return {
        "is_live": False,
        "mode": "demo mode (no model loaded)",
        "intent_id": None,
        "intent_label": matched_label,
        "readable_name": format_intent_name(matched_label),
        "confidence": None,
        "latency_ms": p50_lat,
        "top3": [],
        "reply": generate_chatbot_response(matched_label),
        "error": reason,
    }
