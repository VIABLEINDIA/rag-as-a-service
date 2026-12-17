"""RAG pipeline: Ragie.ai + Claude or Google Gemini + File Search."""
from __future__ import annotations

import io
import json
import mimetypes
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import urlparse

import requests
from anthropic import Anthropic
from google import genai

RAGIE_BASE = "https://api.ragie.ai"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
]
DEFAULT_SCOPE = "tutorial"
# UI label -> Ragie processing mode
MODES = {"fast": "fast", "accurate": "hi_res"}
READY_STATES = {"ready"}
FAILED_STATES = {"failed"}

SYSTEM_TEMPLATE = """You are "Ragie AI", a professional but friendly assistant. Answer the user \
using ONLY the information provided below. Answer informally, directly and concisely, without a \
heading or greeting, but include everything relevant. Use rich Markdown (bold, italics, lists) \
when helpful. If using LaTeX, use double $$ as the delimiter. Do not include raw item IDs or \
other raw fields from the source. Do not use XML or other markup unless the user asks.

If the information below does not contain the answer, say you couldn't find it in the \
uploaded documents and suggest what the user could try (rephrase, upload another document).

<sources>
{sources}
</sources>"""

GEMINI_SYSTEM_INSTRUCTION = """You are a helpful, concise document assistant. Answer the user \
using ONLY the information found in the uploaded documents via File Search. Answer directly and \
concisely, without a heading or greeting, using rich Markdown when helpful. If using LaTeX, use \
double $$ as the delimiter. Do not invent facts or cite external knowledge.

If the uploaded documents do not contain the answer, say you couldn't find it in the uploaded \
documents and suggest what the user could try (rephrase the question or upload another document)."""


class RagieError(RuntimeError):
    """Raised when the Ragie API returns an error or a document fails to index."""


class GeminiError(RuntimeError):
    """Raised when the Gemini API or File Search returns an error."""


@dataclass
class Chunk:
    text: str
    score: float
    document_name: str = "Unknown"


def name_from_url(url: str) -> str:
    """Derive a readable document name from a URL."""
    parsed = urlparse(url)
    tail = parsed.path.rstrip("/").split("/")[-1]
    return tail or parsed.netloc or "document"


def is_valid_url(url: str) -> bool:
    p = urlparse(url.strip())
    return p.scheme in {"http", "https"} and bool(p.netloc)


def _guess_mime_type(name: str, header_content_type: Optional[str] = None) -> Optional[str]:
    """Resolve a clean MIME type from an HTTP Content-Type header or filename."""
    if header_content_type:
        ct = header_content_type.split(";")[0].strip().lower()
        if ct and ct != "application/octet-stream":
            return ct
    guessed, _ = mimetypes.guess_type(name)
    return guessed


def build_system_prompt(chunks: List[Chunk]) -> str:
    if not chunks:
        sources = "(no matching passages were found)"
    else:
        sources = "\n\n".join(
            f"[{i}] ({c.document_name})\n{c.text}" for i, c in enumerate(chunks, 1)
        )
    return SYSTEM_TEMPLATE.format(sources=sources)


class RAGPipeline:
    def __init__(
        self,
        ragie_api_key: str,
        anthropic_api_key: str,
        model: str = DEFAULT_MODEL,
        scope: str = DEFAULT_SCOPE,
        timeout: int = 30,
    ):
        if not ragie_api_key or not anthropic_api_key:
            raise ValueError("Both a Ragie and an Anthropic API key are required.")
        self.model = model
        self.scope = scope
        self.timeout = timeout
        self.client = Anthropic(api_key=anthropic_api_key)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {ragie_api_key}",
                "Accept": "application/json",
            }
        )

    # ---------- Ragie helpers ----------
    def _request(self, method: str, path: str, **kwargs) -> Dict:
        resp = self.session.request(
            method, f"{RAGIE_BASE}{path}", timeout=self.timeout, **kwargs
        )
        if not resp.ok:
            raise RagieError(f"Ragie {method} {path} failed ({resp.status_code}): {resp.text[:300]}")
        return resp.json() if resp.content else {}

    def verify_keys(self) -> None:
        """Cheap call that fails fast on a bad Ragie key."""
        self._request("GET", "/documents", params={"page_size": 1})

    # ---------- Documents ----------
    def upload_document(self, url: str, name: Optional[str] = None, mode: str = "fast") -> Dict:
        if not is_valid_url(url):
            raise ValueError("Please enter a valid http(s) URL.")
        payload = {
            "url": url.strip(),
            "name": name or name_from_url(url),
            "mode": MODES.get(mode, "fast"),
            "metadata": {"scope": self.scope},
        }
        return self._request("POST", "/documents/url", json=payload)

    def get_document(self, document_id: str) -> Dict:
        return self._request("GET", f"/documents/{document_id}")

    def wait_until_ready(self, document_id: str, timeout: int = 180, poll: float = 2.0) -> Dict:
        """Poll until the document is indexed (replaces a blind sleep)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            doc = self.get_document(document_id)
            status = doc.get("status", "")
            if status in READY_STATES:
                return doc
            if status in FAILED_STATES:
                raise RagieError(f"Ragie failed to process the document: {doc.get('error', 'unknown error')}")
            time.sleep(poll)
        raise TimeoutError("Timed out waiting for the document to be indexed. Try again shortly.")

    def list_documents(self) -> List[Dict]:
        data = self._request(
            "GET",
            "/documents",
            params={"filter": json.dumps({"scope": self.scope}), "page_size": 100},
        )
        return data.get("documents", [])

    def delete_document(self, document_id: str) -> None:
        self._request("DELETE", f"/documents/{document_id}")

    # ---------- Retrieval ----------
    def retrieve_chunks(self, query: str, top_k: int = 8, rerank: bool = True) -> List[Chunk]:
        data = self._request(
            "POST",
            "/retrievals",
            json={
                "query": query,
                "top_k": top_k,
                "rerank": rerank,
                "filter": {"scope": self.scope},
            },
        )
        return [
            Chunk(
                text=c.get("text", ""),
                score=float(c.get("score") or 0.0),
                document_name=c.get("document_name", "Unknown"),
            )
            for c in data.get("scored_chunks", [])
        ]

    # ---------- Generation ----------
    @staticmethod
    def _messages(history: List[Dict], query: str) -> List[Dict]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in history if m.get("content")]
        msgs.append({"role": "user", "content": query})
        return msgs

    def generate_response(self, system_prompt: str, query: str, history: Optional[List[Dict]] = None) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=system_prompt,
            messages=self._messages(history or [], query),
        )
        return message.content[0].text

    def stream_response(self, system_prompt: str, query: str, history: Optional[List[Dict]] = None) -> Iterator[str]:
        with self.client.messages.stream(
            model=self.model,
            max_tokens=1500,
            system=system_prompt,
            messages=self._messages(history or [], query),
        ) as stream:
            for text in stream.text_stream:
                yield text

    # ---------- End to end ----------
    def process_query(self, query: str, history: Optional[List[Dict]] = None) -> str:
        chunks = self.retrieve_chunks(query)
        return self.generate_response(build_system_prompt(chunks), query, history)


class GeminiRAGPipeline:
    """Single-key Google Gemini pipeline using File Search and the Interactions API."""

    def __init__(
        self,
        gemini_api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        scope: str = DEFAULT_SCOPE,
        timeout: int = 30,
    ):
        if not gemini_api_key:
            raise ValueError("A Gemini API key is required.")
        self.model = model
        self.scope = scope
        self.timeout = timeout
        self.client = genai.Client(api_key=gemini_api_key)
        self._store_name: Optional[str] = None
        self.last_interaction_id: Optional[str] = None

    def _ensure_store(self) -> str:
        if self._store_name:
            return self._store_name
        for store in self.client.file_search_stores.list():
            if getattr(store, "display_name", None) == self.scope:
                self._store_name = store.name
                return self._store_name
        created = self.client.file_search_stores.create(
            config={"display_name": self.scope}
        )
        self._store_name = created.name
        return self._store_name

    def verify_keys(self) -> None:
        """Fail fast on an invalid Gemini API key."""
        list(self.client.file_search_stores.list(config={"page_size": 1}))

    # ---------- Documents ----------
    def upload_bytes(
        self, data: bytes, name: str, mime_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """Upload raw file bytes into the Gemini File Search store."""
        if not data:
            raise ValueError("Cannot upload an empty file.")
        store_name = self._ensure_store()
        resolved_mime = mime_type or _guess_mime_type(name)
        config: Dict[str, Any] = {"display_name": name}
        if resolved_mime:
            config["mime_type"] = resolved_mime
        buf = io.BytesIO(data)
        buf.name = name
        op = self.client.file_search_stores.upload_to_file_search_store(
            file_search_store_name=store_name,
            file=buf,
            config=config,
        )
        return {"id": getattr(op, "name", name), "name": name, "operation": op}

    def upload_document(
        self, url: str, name: Optional[str] = None, mode: str = "fast"
    ) -> Dict[str, Any]:
        """Fetch a document from a URL and upload it into the File Search store."""
        del mode  # Gemini File Search handles parsing natively
        if not is_valid_url(url):
            raise ValueError("Please enter a valid http(s) URL.")
        resp = requests.get(url.strip(), timeout=self.timeout)
        if not resp.ok:
            raise GeminiError(
                f"Failed to download URL ({resp.status_code}): {url.strip()}"
            )
        doc_name = name or name_from_url(url)
        mime_type = _guess_mime_type(doc_name, resp.headers.get("Content-Type"))
        return self.upload_bytes(resp.content, doc_name, mime_type=mime_type)

    def wait_until_ready(
        self, doc_or_op: Any, timeout: int = 180, poll: float = 2.0
    ) -> Dict[str, Any]:
        """Poll until the File Search indexing operation finishes."""
        op = doc_or_op["operation"] if isinstance(doc_or_op, dict) else doc_or_op
        doc_name = doc_or_op.get("name", "document") if isinstance(doc_or_op, dict) else "document"
        deadline = time.time() + timeout
        while True:
            if getattr(op, "done", False):
                error = getattr(op, "error", None)
                if error:
                    raise GeminiError(f"Gemini File Search failed to process the document: {error}")
                resp = getattr(op, "response", None)
                return {
                    "status": "ready",
                    "name": getattr(resp, "document_name", None) or doc_name,
                }
            if time.time() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for the document to be indexed. Try again shortly."
                )
            time.sleep(poll)
            op = self.client.operations.get(op)

    def list_documents(self) -> List[Dict[str, str]]:
        store_name = self._ensure_store()
        docs = []
        for doc in self.client.file_search_stores.documents.list(parent=store_name):
            raw_state = str(getattr(doc, "state", None) or "active").lower()
            status = raw_state.split(".")[-1].replace("state_", "")
            docs.append(
                {
                    "id": doc.name,
                    "name": getattr(doc, "display_name", None) or doc.name.split("/")[-1],
                    "status": status,
                }
            )
        return docs

    def delete_document(self, document_id: str) -> None:
        self.client.file_search_stores.documents.delete(
            name=document_id, config={"force": True}
        )

    # ---------- Generation ----------
    def reset_chat(self) -> None:
        self.last_interaction_id = None

    @staticmethod
    def _build_input(query: str, history: Optional[List[Dict]], use_history: bool) -> str:
        if not use_history or not history:
            return query
        turns = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}"
            for m in history
            if m.get("content")
        )
        return f"Previous conversation:\n{turns}\n\nUser: {query}" if turns else query

    @staticmethod
    def _record_citations(annotations: Any, seen: set, sources_out: List[Dict]) -> None:
        for ann in annotations or []:
            if getattr(ann, "type", None) != "file_citation":
                continue
            doc_name = getattr(ann, "file_name", None) or "Uploaded document"
            page = getattr(ann, "page_number", None)
            snippet = getattr(ann, "source", None) or ""
            key = (doc_name, page, snippet)
            if key in seen:
                continue
            seen.add(key)
            sources_out.append(
                {
                    "document_name": doc_name,
                    "page_number": page,
                    "text": snippet,
                    "score": None,
                }
            )

    def stream_chat(
        self,
        query: str,
        history: Optional[List[Dict]] = None,
        sources_out: Optional[List[Dict]] = None,
    ) -> Iterator[str]:
        """Stream an answer grounded in the File Search store via Interactions API."""
        store_name = self._ensure_store()
        use_prev = self.last_interaction_id is not None
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "input": self._build_input(query, history, use_history=not use_prev),
            "system_instruction": GEMINI_SYSTEM_INSTRUCTION,
            "tools": [
                {
                    "type": "file_search",
                    "file_search_store_names": [store_name],
                    "top_k": 8,
                }
            ],
            "stream": True,
        }
        if use_prev:
            kwargs["previous_interaction_id"] = self.last_interaction_id

        seen_citations: set = set()
        stream = self.client.interactions.create(**kwargs)
        for event in stream:
            etype = getattr(event, "event_type", None)
            if etype == "interaction.created":
                interaction = getattr(event, "interaction", None)
                if getattr(interaction, "id", None):
                    self.last_interaction_id = interaction.id
            elif etype == "step.delta":
                delta = getattr(event, "delta", None)
                dtype = getattr(delta, "type", None)
                if dtype == "text" and getattr(delta, "text", None):
                    yield delta.text
                elif (
                    dtype == "text_annotation_delta"
                    and sources_out is not None
                ):
                    self._record_citations(
                        getattr(delta, "annotations", None),
                        seen_citations,
                        sources_out,
                    )
            elif etype == "interaction.completed":
                interaction = getattr(event, "interaction", None)
                if getattr(interaction, "id", None):
                    self.last_interaction_id = interaction.id
                if sources_out is not None and interaction is not None:
                    for step in getattr(interaction, "outputs", None) or []:
                        if getattr(step, "type", None) == "text":
                            self._record_citations(
                                getattr(step, "annotations", None),
                                seen_citations,
                                sources_out,
                            )
