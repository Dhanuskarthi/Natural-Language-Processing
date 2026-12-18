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

    # Flip Compare 32-bit vs 8-bit toggle
    cmp_toggle = at.toggle(key="chatbot_compare_toggle")
    cmp_toggle.set_value(True).run()
    assert not at.exception

    # Send one chatbot message
    at.chat_input[0].set_value("I lost my card and need to freeze it").run()
    assert not at.exception
    assert len(at.chat_message) >= 2

    # Click each example button on the Find a model tab
    for btn_key in ["ex_fast_cpu", "ex_small_phone", "ex_most_accurate"]:
        at.button(key=btn_key).click().run()
        assert not at.exception
