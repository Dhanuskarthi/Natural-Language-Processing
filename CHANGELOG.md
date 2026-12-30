# Changelog

## v1.2.0 (2026-12-30)
- Added floating orbs and dynamic registry-computed count-up hero stats in `app/streamlit_app.py` (`_compute_hero_stats`, `_render_hero_stats_countup`) and `app/ui/theme.py`.
- Staggered card and KPI tile entrance animations (`--stagger-idx`) with hover lift and teal glow on cards, buttons, and badges.
- Animated `"Did you mean"` suggestion buttons and added a subtle Send-button pulse on chat input focus, wrapped in `@media (prefers-reduced-motion: no-preference)`.
- Updated Plotly bar chart transition to `600 ms` `cubic-out` and added the `"Before (32-bit) to After (8-bit) morph (%)"` slider in `app/ui/compare_tab.py`.
- Added Screenshots placeholder section to `README.md` and tagged `v1.2.0-motion`.

## v1.1.0 (2026-12-29)
- Centralized Streamlit CSS theme in `app/ui/theme.py` with subtle aurora backdrop, pill tabs, animated chat bubbles, typing indicator, confidence bar, Best match KPI reveal, Plotly bar transitions, and `prefers-reduced-motion` support.
- Fixed feedback button labels (`Helpful` / `Not helpful`) and wrapped inference errors in friendly demo-mode messages.
- Added interactive features: `Number size` slider demo (`32-bit vs 8-bit` tab), top-3 alternative quick-reply chips and `Copy answer` button in Chatbot, and `"How to use this demo"` 4-step guided tour.
- Built static animated landing webpage in `site/` (with `scripts/export_site_data.py` -> `site/data/registry.json`, `scripts/check_numbers.py` verification, and `.github/workflows/pages.yml` GitHub Pages deployment).
- Extended `tests/test_app_smoke.py` with `cmp_number_size_slider` and `test_site_registry_matches_benchmark`.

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
