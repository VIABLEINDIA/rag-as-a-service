"""Streamlit front end for the RAG-as-a-Service demo."""
import itertools
import os
from typing import Dict, List, Union

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL,
    GEMINI_MODELS,
    MODES,
    GeminiError,
    GeminiRAGPipeline,
    RAGPipeline,
    RagieError,
    build_system_prompt,
    is_valid_url,
)

load_dotenv()

PROVIDER_GEMINI = "Google Gemini"
PROVIDER_RAGIE = "Ragie + Claude"
MODEL_CHOICES = ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]

Pipeline = Union[GeminiRAGPipeline, RAGPipeline]


def init_state() -> None:
    st.session_state.setdefault("pipeline", None)
    st.session_state.setdefault("pipeline_provider", None)
    st.session_state.setdefault("messages", [])  # {"role", "content", "sources"?}


def connect_gemini(gemini_key: str, model: str) -> None:
    try:
        pipeline = GeminiRAGPipeline(gemini_key, model=model)
        pipeline.verify_keys()
        st.session_state.pipeline = pipeline
        st.session_state.pipeline_provider = PROVIDER_GEMINI
        st.sidebar.success("Connected to Google Gemini.")
    except Exception as e:  # noqa: BLE001
        st.session_state.pipeline = None
        st.session_state.pipeline_provider = None
        st.sidebar.error(f"Could not connect: {e}")


def connect_ragie(ragie_key: str, anthropic_key: str, model: str) -> None:
    try:
        pipeline = RAGPipeline(ragie_key, anthropic_key, model=model)
        pipeline.verify_keys()
        st.session_state.pipeline = pipeline
        st.session_state.pipeline_provider = PROVIDER_RAGIE
        st.sidebar.success("Connected to Ragie + Claude.")
    except Exception as e:  # noqa: BLE001
        st.session_state.pipeline = None
        st.session_state.pipeline_provider = None
        st.sidebar.error(f"Could not connect: {e}")


def sidebar() -> str:
    st.sidebar.header(":material/key: Configuration")
    provider = st.sidebar.segmented_control(
        "Backend provider",
        [PROVIDER_GEMINI, PROVIDER_RAGIE],
        default=PROVIDER_GEMINI,
        key="provider",
    )
    if provider is None:
        provider = PROVIDER_GEMINI

    if provider == PROVIDER_GEMINI:
        gemini_key = st.sidebar.text_input(
            "Gemini API key",
            type="password",
            value=os.getenv("GEMINI_API_KEY", ""),
            key="gemini_key",
        )
        default_gemini = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        gemini_options = (
            GEMINI_MODELS
            if default_gemini in GEMINI_MODELS
            else [default_gemini] + GEMINI_MODELS
        )
        model = st.sidebar.selectbox(
            "Gemini model",
            gemini_options,
            index=gemini_options.index(default_gemini),
            key="gemini_model",
        )
        st.sidebar.caption("Uses Gemini File Search + Interactions API with a single key.")
        if st.sidebar.button("Connect", type="primary", width="stretch", key="connect_btn"):
            if gemini_key:
                connect_gemini(gemini_key, model)
            else:
                st.sidebar.error("Please provide your Gemini API key.")
    else:
        ragie_key = st.sidebar.text_input(
            "Ragie API key",
            type="password",
            value=os.getenv("RAGIE_API_KEY", ""),
            key="ragie_key",
        )
        anthropic_key = st.sidebar.text_input(
            "Anthropic API key",
            type="password",
            value=os.getenv("ANTHROPIC_API_KEY", ""),
            key="anthropic_key",
        )
        default_claude = os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
        options = (
            MODEL_CHOICES
            if default_claude in MODEL_CHOICES
            else [default_claude] + MODEL_CHOICES
        )
        model = st.sidebar.selectbox(
            "Claude model",
            options,
            index=options.index(default_claude),
            key="claude_model",
        )
        if st.sidebar.button("Connect", type="primary", width="stretch", key="connect_btn"):
            if ragie_key and anthropic_key:
                connect_ragie(ragie_key, anthropic_key, model)
            else:
                st.sidebar.error("Please provide both API keys.")

    if st.session_state.pipeline and st.session_state.pipeline_provider == provider:
        st.session_state.pipeline.model = model
        if st.sidebar.button(
            "Clear chat",
            icon=":material/refresh:",
            width="stretch",
            key="clear_chat_btn",
        ):
            st.session_state.messages = []
            if callable(getattr(st.session_state.pipeline, "reset_chat", None)):
                st.session_state.pipeline.reset_chat()
            st.rerun()

    return provider


def upload_section(pipeline: Pipeline, is_gemini: bool = False) -> None:
    st.subheader(":material/description: Documents")

    with st.form("upload_form", clear_on_submit=True):
        uploaded_file = None
        if is_gemini:
            uploaded_file = st.file_uploader(
                "Upload file",
                type=["pdf", "txt", "md", "csv", "json", "html", "docx"],
                key="upload_file",
            )
        url = st.text_input(
            "Document URL",
            placeholder="https://example.com/paper.pdf",
            key="upload_url",
        )
        if is_gemini:
            name = st.text_input("Name (optional)", key="upload_name")
            mode = "fast"
        else:
            c1, c2 = st.columns([3, 1])
            name = c1.text_input("Name (optional)", key="upload_name")
            mode = c2.selectbox(
                "Mode",
                list(MODES),
                help="fast = quick; accurate = better for tables/scans",
                key="upload_mode",
            )
        submitted = st.form_submit_button(
            "Upload & index",
            icon=":material/upload:",
            width="stretch",
        )

    if submitted:
        if is_gemini and uploaded_file is not None:
            try:
                with st.spinner("Uploading and indexing into Gemini File Search…"):
                    doc = pipeline.upload_bytes(
                        uploaded_file.getvalue(),
                        name or uploaded_file.name,
                        mime_type=uploaded_file.type or None,
                    )
                    pipeline.wait_until_ready(doc)
                st.success(f"Indexed “{doc.get('name', uploaded_file.name)}”.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Upload failed: {e}")
        elif not is_valid_url(url):
            msg = (
                "Please upload a file or enter a valid http(s) URL."
                if is_gemini
                else "Please enter a valid http(s) URL."
            )
            st.error(msg)
        else:
            try:
                spinner_msg = (
                    "Fetching and indexing into Gemini File Search…"
                    if is_gemini
                    else "Uploading and indexing… (accurate mode can take a few minutes)"
                )
                with st.spinner(spinner_msg):
                    doc = pipeline.upload_document(url, name or None, mode)
                    pipeline.wait_until_ready(doc)
                st.success(f"Indexed “{doc.get('name', url)}”.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Upload failed: {e}")

    try:
        docs = pipeline.list_documents()
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not list documents: {e}")
        return

    if not docs:
        st.info("No documents yet. Upload one above to start asking questions.")
        return

    with st.expander(f"Indexed documents ({len(docs)})", expanded=False):
        for d in docs:
            col1, col2, col3 = st.columns([5, 2, 1], vertical_alignment="center")
            col1.write(d.get("name", d["id"]))
            col2.caption(d.get("status", ""))
            if col3.button(
                "",
                icon=":material/delete:",
                key=f"del_{d['id']}",
                help="Delete document",
            ):
                try:
                    pipeline.delete_document(d["id"])
                    st.rerun()
                except (RagieError, GeminiError) as e:
                    st.error(str(e))


def render_sources(sources: List[Dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            doc_name = s.get("document_name", "Uploaded document")
            score = s.get("score")
            page = s.get("page_number")
            if score is not None:
                st.markdown(f"**[{i}] {doc_name}** · relevance {score:.2f}")
            elif page is not None:
                st.markdown(f"**[{i}] {doc_name}** · page {page}")
            else:
                st.markdown(f"**[{i}] {doc_name}**")
            text = s.get("text") or ""
            if text:
                st.caption(text[:400] + ("…" if len(text) > 400 else ""))


def chat_section(pipeline: Pipeline, is_gemini: bool = False) -> None:
    st.subheader(":material/chat: Ask your documents")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources(m.get("sources") or [])

    query = st.chat_input(
        "Ask a question about your documents",
        submit_mode="disable",
        key="chat_input",
    )
    if not query:
        return

    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            if is_gemini:
                sources: List[Dict] = []
                stream = pipeline.stream_chat(query, history, sources_out=sources)
                with st.status(":shimmer[Searching documents…]", type="compact") as status:
                    first_chunk = next(stream, None)
                    status.update(label="Searched documents", state="complete")
                full_stream = (
                    itertools.chain([first_chunk], stream)
                    if first_chunk is not None
                    else iter(())
                )
                answer = st.write_stream(full_stream, cursor=":primary[▍]")
            else:
                with st.status(":shimmer[Searching documents…]", type="compact") as status:
                    chunks = pipeline.retrieve_chunks(query)
                    status.update(
                        label=f"Retrieved {len(chunks)} passage{'s' if len(chunks) != 1 else ''}",
                        state="complete",
                    )
                answer = st.write_stream(
                    pipeline.stream_response(
                        build_system_prompt(chunks), query, history
                    ),
                    cursor=":primary[▍]",
                )
                sources = [c.__dict__ for c in chunks]

            render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:  # noqa: BLE001
            st.error(f"Error generating response: {e}")


def main() -> None:
    st.set_page_config(
        page_title="RAG-as-a-Service",
        page_icon=":material/search:",
        layout="wide",
    )
    init_state()
    st.title(":material/search: RAG-as-a-Service")
    provider = sidebar()
    if provider == PROVIDER_GEMINI:
        st.caption("Google Gemini File Search + Interactions API (single key)")
    else:
        st.caption("Ragie.ai for retrieval · Claude for answers")

    pipeline = st.session_state.pipeline
    if not pipeline or st.session_state.pipeline_provider != provider:
        key_hint = (
            "Enter your Gemini API key in the sidebar and click **Connect** to begin."
            if provider == PROVIDER_GEMINI
            else "Enter your Ragie and Anthropic API keys in the sidebar and click **Connect** to begin."
        )
        st.info(key_hint)
        return

    is_gemini = provider == PROVIDER_GEMINI
    left, right = st.columns([2, 3], gap="large")
    with left:
        upload_section(pipeline, is_gemini=is_gemini)
    with right:
        chat_section(pipeline, is_gemini=is_gemini)


if __name__ == "__main__":
    main()
