"""Run the real Streamlit app headlessly. Uses the saved model in models/
(it is trained automatically when missing)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def at():
    app = AppTest.from_file(APP, default_timeout=300)
    app.run()
    return app


def test_app_renders_all_tabs(at):
    assert not at.exception
    assert len(at.tabs) == 5
    assert any("Churn rate" in m.value for m in at.markdown)


def test_predict_form(at):
    form_btn = [b for b in at.button if b.label == "Predict churn risk"]
    assert form_btn
    form_btn[0].click().run()
    assert not at.exception
    assert any("risk</span>" in m.value for m in at.markdown)
    assert any("Suggested actions" in m.value for m in at.markdown)


def test_threshold_slider(at):
    at.slider[0].set_value(0.3).run()
    assert not at.exception
