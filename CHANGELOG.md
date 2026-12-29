# Changelog

## v1.0.1 (2026-12-29)
- Fixed demo-mode keyword fallback (`keyword_match_intent`) to return `None` on non-banking queries so the chatbot replies `"I can only help with banking questions."` with `"Demo mode (no model loaded) | No match"` instead of defaulting to `card_not_working`.
- Added unit and `AppTest` smoke tests for demo-mode out-of-scope handling (`tests/test_quality_and_chatbot.py`, `tests/test_app_smoke.py`).
- Cleaned unused `F401` imports across `selector/`, `tests/`, and `.github/workflows/ci.yml`, and added a non-blocking `F401` lint check in CI.
- Note: Playwright screenshot capture was skipped locally because `playwright` is not installed in the local environment.

## v1.0-final-review (2026-12-18)
- Simplified Streamlit UI to 3 clean tabs (`Chatbot`, `Find a model`, `32-bit vs 8-bit`), hidden sidebar, and collapsed About expander.
- Upgraded Banking77 Chatbot with small-talk handling, `< 0.20` out-of-scope detection, `< 0.50` top-3 disambiguation, `"Other possible meanings"` expander, specific replies for all 77 intents, and 20-sample Evaluate tool.
- Added Hugging Face Hub (`Dhanuskarthi/compressroute-models`) ONNX loader with SHA-256 manifest verification (`app/model_manifest.json`) and pure-Python WordPiece fallback.
- Rewrote selector explanations in plain words and added 6-row ONNX comparison table marking best accuracy, size, and speed.
- Added Streamlit `AppTest` smoke test, `scripts/check_numbers.py`, and final review docs (`docs/FINAL_REVIEW.md`, `docs/DEMO_SCRIPT.md`, `docs/VIVA_QA.md`).
