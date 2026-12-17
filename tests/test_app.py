import pathlib
import sys
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

APP_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
APP_PATH = str(APP_DIR / "app.py")


def test_app_initial_state_defaults_to_google_gemini():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    assert at.segmented_control(key="provider").value == "Google Gemini"
    assert len(at.sidebar.text_input) == 1
    assert at.sidebar.text_input[0].label == "Gemini API key"
    assert "Gemini API key" in at.info[0].value


def test_app_switch_to_ragie_shows_both_keys():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    at.segmented_control(key="provider").set_value("Ragie + Claude").run()
    assert not at.exception
    labels = [w.label for w in at.sidebar.text_input]
    assert labels == ["Ragie API key", "Anthropic API key"]


def test_app_connect_gemini_missing_key_shows_error():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    at.sidebar.text_input(key="gemini_key").set_value("")
    at.sidebar.button(key="connect_btn").click().run()
    assert not at.exception
    assert any("Gemini API key" in err.value for err in at.sidebar.error)


def test_app_connect_gemini_success_renders_workspace():
    fake_pipeline = MagicMock()
    fake_pipeline.list_documents.return_value = []
    with patch("rag_pipeline.GeminiRAGPipeline", return_value=fake_pipeline):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.text_input(key="gemini_key").set_value("test-gemini-key")
        at.sidebar.button(key="connect_btn").click().run()
    assert not at.exception
    fake_pipeline.verify_keys.assert_called_once()
    assert any("Connected to Google Gemini" in s.value for s in at.sidebar.success)
    assert any("No documents yet" in info.value for info in at.info)
