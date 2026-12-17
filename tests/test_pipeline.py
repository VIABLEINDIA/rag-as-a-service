import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rag_pipeline import (Chunk, GeminiError, GeminiRAGPipeline, RAGPipeline,
                          RagieError, build_system_prompt, is_valid_url,
                          name_from_url)


def make_pipeline():
    return RAGPipeline("rk", "ak")


def fake_resp(json_data, ok=True, status=200):
    r = MagicMock()
    r.ok, r.status_code, r.text = ok, status, "err"
    r.content = b"x"
    r.json.return_value = json_data
    return r


def test_url_helpers():
    assert is_valid_url("https://a.com/x.pdf")
    assert not is_valid_url("ftp://a.com")
    assert not is_valid_url("not a url")
    assert name_from_url("https://a.com/docs/paper.pdf") == "paper.pdf"
    assert name_from_url("https://a.com/") == "a.com"


def test_requires_keys():
    with pytest.raises(ValueError):
        RAGPipeline("", "x")


def test_system_prompt_with_and_without_chunks():
    assert "no matching passages" in build_system_prompt([])
    p = build_system_prompt([Chunk("hello", 0.9, "doc.pdf")])
    assert "[1] (doc.pdf)" in p and "hello" in p


def test_retrieve_chunks_parses_response():
    p = make_pipeline()
    p.session.request = MagicMock(return_value=fake_resp(
        {"scored_chunks": [{"text": "t", "score": 0.5, "document_name": "d"}]}))
    chunks = p.retrieve_chunks("q")
    assert chunks == [Chunk("t", 0.5, "d")]
    body = p.session.request.call_args.kwargs["json"]
    assert body["filter"] == {"scope": "tutorial"}


def test_upload_maps_accurate_mode_and_scope():
    p = make_pipeline()
    p.session.request = MagicMock(return_value=fake_resp({"id": "1"}))
    p.upload_document("https://a.com/f.pdf", mode="accurate")
    body = p.session.request.call_args.kwargs["json"]
    assert body["mode"] == "hi_res" and body["metadata"] == {"scope": "tutorial"}
    with pytest.raises(ValueError):
        p.upload_document("nope")


def test_wait_until_ready_and_failure():
    p = make_pipeline()
    p.get_document = MagicMock(side_effect=[{"status": "chunked"}, {"status": "ready"}])
    assert p.wait_until_ready("1", poll=0)["status"] == "ready"
    p.get_document = MagicMock(return_value={"status": "failed", "error": "bad"})
    with pytest.raises(RagieError):
        p.wait_until_ready("1", poll=0)


def test_api_error_raises():
    p = make_pipeline()
    p.session.request = MagicMock(return_value=fake_resp({}, ok=False, status=401))
    with pytest.raises(RagieError):
        p.verify_keys()


def test_gemini_requires_key():
    with pytest.raises(ValueError):
        GeminiRAGPipeline("")


def test_gemini_ensure_store_reuses_or_creates():
    with patch("rag_pipeline.genai.Client") as mock_client_cls:
        client = mock_client_cls.return_value
        client.file_search_stores.list.return_value = [
            SimpleNamespace(name="fileSearchStores/existing", display_name="tutorial")
        ]
        p = GeminiRAGPipeline("gk")
        assert p._ensure_store() == "fileSearchStores/existing"
        client.file_search_stores.create.assert_not_called()

        client.file_search_stores.list.return_value = []
        client.file_search_stores.create.return_value = SimpleNamespace(
            name="fileSearchStores/new"
        )
        p2 = GeminiRAGPipeline("gk")
        assert p2._ensure_store() == "fileSearchStores/new"


def test_gemini_upload_url_and_wait():
    with patch("rag_pipeline.genai.Client") as mock_client_cls, patch(
        "rag_pipeline.requests.get"
    ) as mock_get:
        client = mock_client_cls.return_value
        client.file_search_stores.list.return_value = [
            SimpleNamespace(name="fileSearchStores/s1", display_name="tutorial")
        ]
        pending_op = SimpleNamespace(name="operations/1", done=False, error=None)
        done_op = SimpleNamespace(
            name="operations/1",
            done=True,
            error=None,
            response=SimpleNamespace(document_name="fileSearchStores/s1/documents/d1"),
        )
        client.file_search_stores.upload_to_file_search_store.return_value = pending_op
        client.operations.get.return_value = done_op
        mock_get.return_value = MagicMock(
            ok=True, content=b"%PDF-1.4", headers={"Content-Type": "application/pdf"}
        )

        p = GeminiRAGPipeline("gk")
        doc = p.upload_document("https://a.com/paper.pdf")
        assert doc["name"] == "paper.pdf"
        res = p.wait_until_ready(doc, poll=0)
        assert res["status"] == "ready"
        assert res["name"] == "fileSearchStores/s1/documents/d1"

        failed_op = SimpleNamespace(done=True, error="bad file")
        with pytest.raises(GeminiError):
            p.wait_until_ready({"operation": failed_op, "name": "x"}, poll=0)


def test_gemini_list_and_delete_document():
    with patch("rag_pipeline.genai.Client") as mock_client_cls:
        client = mock_client_cls.return_value
        client.file_search_stores.list.return_value = [
            SimpleNamespace(name="fileSearchStores/s1", display_name="tutorial")
        ]
        client.file_search_stores.documents.list.return_value = [
            SimpleNamespace(
                name="fileSearchStores/s1/documents/d1",
                display_name="paper.pdf",
                state="STATE_ACTIVE",
            )
        ]
        p = GeminiRAGPipeline("gk")
        docs = p.list_documents()
        assert docs == [
            {
                "id": "fileSearchStores/s1/documents/d1",
                "name": "paper.pdf",
                "status": "active",
            }
        ]
        p.delete_document("fileSearchStores/s1/documents/d1")
        client.file_search_stores.documents.delete.assert_called_once_with(
            name="fileSearchStores/s1/documents/d1", config={"force": True}
        )


def test_gemini_stream_chat_collects_citations_and_interaction_id():
    with patch("rag_pipeline.genai.Client") as mock_client_cls:
        client = mock_client_cls.return_value
        client.file_search_stores.list.return_value = [
            SimpleNamespace(name="fileSearchStores/s1", display_name="tutorial")
        ]
        events = [
            SimpleNamespace(
                event_type="interaction.created",
                interaction=SimpleNamespace(id="int_1"),
            ),
            SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(type="text", text="Hello "),
            ),
            SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(type="text", text="world."),
            ),
            SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(
                    type="text_annotation_delta",
                    annotations=[
                        SimpleNamespace(
                            type="file_citation",
                            file_name="paper.pdf",
                            page_number=2,
                            source="excerpt text",
                        )
                    ],
                ),
            ),
            SimpleNamespace(
                event_type="interaction.completed",
                interaction=SimpleNamespace(id="int_1", outputs=[]),
            ),
        ]
        client.interactions.create.return_value = iter(events)

        p = GeminiRAGPipeline("gk")
        sources = []
        text = "".join(p.stream_chat("hi", sources_out=sources))
        assert text == "Hello world."
        assert p.last_interaction_id == "int_1"
        assert sources == [
            {
                "document_name": "paper.pdf",
                "page_number": 2,
                "text": "excerpt text",
                "score": None,
            }
        ]
        call_kw = client.interactions.create.call_args.kwargs
        assert call_kw["tools"][0]["file_search_store_names"] == ["fileSearchStores/s1"]
