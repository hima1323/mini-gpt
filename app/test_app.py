"""Streamlit AppTest checks for the demo (run with pytest app/test_app.py)."""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CKPT = Path(os.environ.get("MINIGPT_CKPT", ROOT / "checkpoints" / "shakespeare-char-cpu.pt"))

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="no checkpoint")
APP = str(ROOT / "app" / "streamlit_app.py")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_loads_with_header():
    at = _app()
    html = " ".join(m.value for m in at.markdown)
    assert "mini-gpt" in html and "parameters" in html


def test_write_generates_text():
    at = _app()
    at.slider[0].set_value(100)
    at.number_input[0].set_value(7)
    at.button[0].click().run()
    assert not at.exception, at.exception
    page = [m.value for m in at.markdown if "class='mg-page'" in m.value]
    assert page and "ROMEO" in page[0] and "characters in" in page[0]


def test_unknown_character_shows_error():
    at = _app()
    at.text_area[0].set_value("Hello €")
    at.button[0].click().run()
    assert at.error and "not in the vocabulary" in at.error[0].value


@pytest.mark.parametrize("head", ["All heads (average)", "Head 1"])
def test_attention_view(head):
    at = _app()
    at.segmented_control[0].set_value("Attention").run()
    at.selectbox[1].set_value(head).run()
    assert not at.exception, at.exception
    assert at.caption and "looks most at" in at.caption[0].value


def test_preset_fills_prompt():
    at = _app()
    at.button_group(key="preset").set_value("Juliet").run()
    assert at.text_area[0].value.startswith("JULIET:")
    at.button[0].click().run()
    page = [m.value for m in at.markdown if "class='mg-page'" in m.value]
    assert page and "JULIET" in page[0]


def test_line_break_head_shortcut():
    at = _app()
    at.segmented_control[0].set_value("Attention").run()
    at.button[0].click().run()
    assert at.selectbox[0].value == 2 and at.selectbox[1].value == "Head 4"
    assert not at.exception, at.exception


def test_model_view():
    at = _app()
    at.segmented_control[0].set_value("The model").run()
    assert not at.exception, at.exception
    assert any("mg-spec" in m.value and "Parameters" in m.value for m in at.markdown)
