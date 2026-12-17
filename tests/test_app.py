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
    assert any("Psalm 119:105" in md.value for md in at.markdown)


def test_app_next_verse_button_rotates_bible_verse():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert any("Psalm 119:105" in md.value for md in at.markdown)
    at.button(key="next_verse_btn").click().run()
    assert not at.exception
    assert any("James 1:5" in md.value for md in at.markdown)


def test_app_verse_topic_filter_switches_topic_and_resets_index():
    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    at.button(key="next_verse_btn").click().run()
    assert any("James 1:5" in md.value for md in at.markdown)
    at.segmented_control(key="verse_topic").set_value("Peace").run()
    assert not at.exception
    assert any("John 14:27" in md.value for md in at.markdown)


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
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.sidebar.text_input(key="gemini_key").set_value("test-gemini-key")
        at.sidebar.button(key="connect_btn").click().run()
    assert not at.exception
    fake_pipeline.verify_keys.assert_called_once()
    assert any("Connected to Google Gemini" in s.value for s in at.sidebar.success)
    assert any("No documents yet" in info.value for info in at.info)


def test_app_after_upload_shows_bible_verse_and_ask_doubts_chat():
    fake_pipeline = MagicMock()
    fake_pipeline.list_documents.return_value = [
        {"id": "docs/1", "name": "sermon-notes.pdf", "status": "active"}
    ]

    def fake_stream(query, history, sources_out=None):
        if sources_out is not None:
            sources_out.append(
                {
                    "document_name": "sermon-notes.pdf",
                    "page_number": 3,
                    "text": "Faith comes by hearing.",
                    "score": None,
                }
            )
        yield "Here is a clear answer from your notes."

    fake_pipeline.stream_chat.side_effect = fake_stream

    with patch("rag_pipeline.GeminiRAGPipeline", return_value=fake_pipeline):
        at = AppTest.from_file(APP_PATH, default_timeout=20).run()
        at.sidebar.text_input(key="gemini_key").set_value("test-gemini-key")
        at.sidebar.button(key="connect_btn").click().run()
        assert not at.exception
        assert at.button(key="manage_docs_btn").label == "Documents (1)"
        assert any("Ask your doubts" in sh.value for sh in at.subheader)
        assert at.chat_input(key="chat_input") is not None

        at.chat_input(key="chat_input").set_value("What is the key message?").run()
    assert not at.exception
    assert any(
        "Here is a clear answer from your notes." in md.value for md in at.markdown
    )
    assert any("sermon-notes.pdf" in md.value for md in at.markdown)
