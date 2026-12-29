"""Streamlit AppTest smoke tests for CompressRoute UI."""

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_app_smoke():
    """Opens app/streamlit_app.py via AppTest and exercises all core flows."""
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    # Exactly 3 tabs and no sidebar widgets
    assert len(at.tabs) == 3
    assert [t.label for t in at.tabs] == ["Chatbot", "Find a model", "32-bit vs 8-bit"]
    assert len(at.sidebar) == 0

    # 1. Send small talk
    at.chat_input[0].set_value("hi").run()
    assert not at.exception

    # 2. Flip Compare 32-bit vs 8-bit toggle
    cmp_toggle = at.toggle(key="chatbot_compare_toggle")
    cmp_toggle.set_value(True).run()
    assert not at.exception

    # 3. Send normal banking question
    at.chat_input[0].set_value("I lost my card and need to freeze it").run()
    assert not at.exception
    assert len(at.chat_message) >= 4

    # 4. Send out-of-scope message
    at.chat_input[0].set_value("what is the weather on mars").run()
    assert not at.exception

    # 5. Click each example button on Find a model tab
    for btn_key in ["ex_fast_cpu", "ex_small_phone", "ex_most_accurate"]:
        at.button(key=btn_key).click().run()
        assert not at.exception

    # 6. Exercise 32-bit vs 8-bit metric radio & interactive number size slider
    at.radio(key="cmp_metric_radio").set_value("Speed").run()
    assert not at.exception
    at.select_slider(key="cmp_number_size_slider").set_value("32-bit (FP32)").run()
    assert not at.exception


def test_site_registry_matches_benchmark():
    """Verifies site/data/registry.json matches benchmark/results/registry.json exactly."""
    import json

    root = Path(__file__).resolve().parent.parent
    bench_data = json.loads((root / "benchmark" / "results" / "registry.json").read_text(encoding="utf-8"))
    site_data = json.loads((root / "site" / "data" / "registry.json").read_text(encoding="utf-8"))
    assert site_data == bench_data


def test_chatbot_demo_mode_out_of_scope(monkeypatch):
    """Verifies chatbot shows out-of-scope reply and No match caption in demo mode."""
    import app.inference as inf

    monkeypatch.setattr(
        inf,
        "resolve_model_paths",
        lambda *args, **kwargs: (None, None, "Simulated missing model"),
    )

    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    at.chat_input[0].set_value("what is the weather in paris").run()
    assert not at.exception
    bot_msgs = [m for m in at.chat_message if m.name == "assistant"]
    assert any("I can only help with banking questions." in str(m.markdown[0].value) for m in bot_msgs if m.markdown)
    assert any("Demo mode (no model loaded) | No match" in str(c.value) for m in bot_msgs for c in m.caption)
