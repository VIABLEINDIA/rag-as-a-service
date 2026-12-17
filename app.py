"""Streamlit front end for the Bible Verse & Ask Your Doubts RAG app."""
import itertools
import os
from typing import Dict, List, Optional, Tuple, Union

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

# Public-domain King James Version (KJV) verses grouped by topic
BIBLE_VERSES_BY_TOPIC: Dict[str, List[Tuple[str, str]]] = {
    "Wisdom": [
        (
            "Thy word is a lamp unto my feet, and a light unto my path.",
            "Psalm 119:105 (KJV)",
        ),
        (
            "If any of you lack wisdom, let him ask of God, that giveth to all men liberally, and upbraideth not; and it shall be given him.",
            "James 1:5 (KJV)",
        ),
        (
            "For the LORD giveth wisdom: out of his mouth cometh knowledge and understanding.",
            "Proverbs 2:6 (KJV)",
        ),
    ],
    "Peace": [
        (
            "Peace I leave with you, my peace I give unto you: not as the world giveth, give I unto you. Let not your heart be troubled, neither let it be afraid.",
            "John 14:27 (KJV)",
        ),
        (
            "Thou wilt keep him in perfect peace, whose mind is stayed on thee: because he trusteth in thee.",
            "Isaiah 26:3 (KJV)",
        ),
        (
            "The LORD is my shepherd; I shall not want. He maketh me to lie down in green pastures: he leadeth me beside the still waters.",
            "Psalm 23:1–2 (KJV)",
        ),
    ],
    "Faith": [
        (
            "Trust in the LORD with all thine heart; and lean not unto thine own understanding.",
            "Proverbs 3:5 (KJV)",
        ),
        (
            "Now faith is the substance of things hoped for, the evidence of things not seen.",
            "Hebrews 11:1 (KJV)",
        ),
        (
            "Ask, and it shall be given you; seek, and ye shall find; knock, and it shall be opened unto you.",
            "Matthew 7:7 (KJV)",
        ),
    ],
    "Strength": [
        (
            "Fear thou not; for I am with thee: be not dismayed; for I am thy God: I will strengthen thee; yea, I will help thee.",
            "Isaiah 41:10 (KJV)",
        ),
        (
            "God is our refuge and strength, a very present help in trouble.",
            "Psalm 46:1 (KJV)",
        ),
        (
            "Be strong and of a good courage; be not afraid, neither be thou dismayed: for the LORD thy God is with thee whithersoever thou goest.",
            "Joshua 1:9 (KJV)",
        ),
    ],
}
VERSE_TOPICS = list(BIBLE_VERSES_BY_TOPIC.keys())

DOUBT_SUGGESTIONS: Dict[str, str] = {
    ":material/summarize: Summarize key message": "Summarize the main message and key points from the uploaded documents.",
    ":material/lightbulb: Main takeaways": "What are the most important lessons or takeaways from these documents?",
    ":material/help: Clarify difficult parts": "Explain the most complex or difficult parts in simple, clear words.",
    ":material/favorite: Encouraging insights": "Share the most encouraging insights or guidance found in these documents.",
}

Pipeline = Union[GeminiRAGPipeline, RAGPipeline]


def init_state() -> None:
    st.session_state.setdefault("pipeline", None)
    st.session_state.setdefault("pipeline_provider", None)
    st.session_state.setdefault("messages", [])  # {"role", "content", "sources"?}
    st.session_state.setdefault("verse_index", 0)
    st.session_state.setdefault("upload_notice", None)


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


def reset_verse_index() -> None:
    st.session_state.verse_index = 0


def next_verse() -> None:
    topic = st.session_state.get("verse_topic") or VERSE_TOPICS[0]
    verses = BIBLE_VERSES_BY_TOPIC.get(topic, BIBLE_VERSES_BY_TOPIC[VERSE_TOPICS[0]])
    st.session_state.verse_index = (st.session_state.verse_index + 1) % len(verses)


def render_bible_verse() -> None:
    with st.container(border=True):
        header_col, btn_col = st.columns([5, 2], vertical_alignment="center")
        header_col.markdown("#### :material/auto_stories: Daily Bible verse")
        with btn_col:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.button(
                    "Next verse",
                    icon=":material/refresh:",
                    type="tertiary",
                    key="next_verse_btn",
                    on_click=next_verse,
                )

        topic = st.segmented_control(
            "Verse topic",
            VERSE_TOPICS,
            default=VERSE_TOPICS[0],
            label_visibility="collapsed",
            key="verse_topic",
            on_change=reset_verse_index,
        )
        active_topic = topic or VERSE_TOPICS[0]
        verses = BIBLE_VERSES_BY_TOPIC[active_topic]
        idx = st.session_state.verse_index % len(verses)
        verse_text, verse_ref = verses[idx]

        st.markdown(f"### *“{verse_text}”*")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f":orange-badge[{verse_ref}]")
            st.caption(f"{active_topic} · {idx + 1} of {len(verses)}")


def upload_form_panel(pipeline: Pipeline, is_gemini: bool, form_key: str) -> None:
    with st.form(form_key, clear_on_submit=True, border=False):
        uploaded_file = None
        if is_gemini:
            uploaded_file = st.file_uploader(
                "Upload file",
                type=["pdf", "txt", "md", "csv", "json", "html", "docx"],
                key=f"{form_key}_file",
            )
        url = st.text_input(
            "Document URL",
            placeholder="https://example.com/study-notes.pdf",
            key=f"{form_key}_url",
        )
        if is_gemini:
            name = st.text_input("Document name (optional)", key=f"{form_key}_name")
            mode = "fast"
        else:
            c1, c2 = st.columns([3, 1])
            name = c1.text_input("Document name (optional)", key=f"{form_key}_name")
            mode = c2.selectbox(
                "Mode",
                list(MODES),
                help="fast = quick; accurate = better for tables/scans",
                key=f"{form_key}_mode",
            )
        submitted = st.form_submit_button(
            "Upload & index",
            icon=":material/upload:",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    if is_gemini and uploaded_file is not None:
        try:
            with st.spinner("Uploading and indexing into Gemini File Search…"):
                doc = pipeline.upload_bytes(
                    uploaded_file.getvalue(),
                    name or uploaded_file.name,
                    mime_type=uploaded_file.type or None,
                )
                pipeline.wait_until_ready(doc)
            st.session_state.upload_notice = (
                f"Indexed “{doc.get('name', uploaded_file.name)}”."
            )
            st.rerun()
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
            st.session_state.upload_notice = f"Indexed “{doc.get('name', url)}”."
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Upload failed: {e}")


def render_document_list(pipeline: Pipeline, docs: List[Dict]) -> None:
    if not docs:
        st.caption("No documents indexed yet.")
        return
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


@st.dialog("Manage documents", width="medium")
def documents_dialog(pipeline: Pipeline, is_gemini: bool, docs: List[Dict]) -> None:
    st.caption("Upload another study file or URL, or remove indexed documents.")
    upload_form_panel(pipeline, is_gemini, form_key="dialog_upload_form")
    st.subheader(f"Indexed documents ({len(docs)})", anchor=False)
    render_document_list(pipeline, docs)


def render_sources(sources: List[Dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/source_notes:"):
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


def ask_doubts_section(pipeline: Pipeline, is_gemini: bool) -> None:
    st.subheader(":material/help: Ask your doubts")
    st.caption("Ask questions about your uploaded documents and receive grounded answers.")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources(m.get("sources") or [])

    query: Optional[str] = st.chat_input(
        "Ask your doubts about your uploaded documents...",
        submit_mode="disable",
        key="chat_input",
    )

    if not st.session_state.messages:
        suggestions_slot = st.empty()
        picked = suggestions_slot.pills(
            "Suggested doubts",
            list(DOUBT_SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key="doubt_suggestions",
        )
        if picked and not query:
            query = DOUBT_SUGGESTIONS[picked]
        if query:
            suggestions_slot.empty()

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
                with st.status(":shimmer[Searching your documents…]", type="compact") as status:
                    first_chunk = next(stream, None)
                    status.update(label="Searched documents", state="complete")
                full_stream = (
                    itertools.chain([first_chunk], stream)
                    if first_chunk is not None
                    else iter(())
                )
                answer = st.write_stream(full_stream, cursor=":primary[▍]")
            else:
                with st.status(":shimmer[Searching your documents…]", type="compact") as status:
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
        page_title="Bible Verse & Ask Your Doubts",
        page_icon=":material/menu_book:",
        layout="centered",
    )
    init_state()

    provider = sidebar()
    pipeline = st.session_state.pipeline
    is_connected = bool(pipeline and st.session_state.pipeline_provider == provider)
    is_gemini = provider == PROVIDER_GEMINI

    docs: List[Dict] = []
    docs_error: Optional[str] = None
    if is_connected:
        try:
            docs = pipeline.list_documents()
        except Exception as e:  # noqa: BLE001
            docs_error = str(e)

    title_col, action_col = st.columns([4, 2], vertical_alignment="center")
    with title_col:
        st.title(":material/menu_book: Word & Wisdom")
        st.caption(
            "Google Gemini File Search · Daily reflection & document Q&A"
            if is_gemini
            else "Ragie.ai + Claude · Daily reflection & document Q&A"
        )
    if is_connected and docs:
        with action_col:
            with st.container(horizontal=True, horizontal_alignment="right"):
                if st.button(
                    f"Documents ({len(docs)})",
                    icon=":material/folder:",
                    key="manage_docs_btn",
                ):
                    documents_dialog(pipeline, is_gemini, docs)

    if notice := st.session_state.pop("upload_notice", None):
        st.success(notice, icon=":material/check_circle:")

    render_bible_verse()

    if not is_connected:
        key_hint = (
            "Enter your Gemini API key in the sidebar and click **Connect** to begin."
            if is_gemini
            else "Enter your Ragie and Anthropic API keys in the sidebar and click **Connect** to begin."
        )
        st.info(key_hint, icon=":material/key:")
        return

    if docs_error:
        st.warning(f"Could not list documents: {docs_error}")

    if not docs:
        with st.container(border=True):
            st.subheader(":material/upload_file: Upload your document")
            st.caption(
                "Upload a PDF, text, Markdown, or URL to unlock the Bible verse & Ask your doubts workspace."
            )
            upload_form_panel(pipeline, is_gemini, form_key="main_upload_form")
        st.info(
            "No documents yet. Upload a file or URL above to ask your doubts.",
            icon=":material/info:",
        )
        return

    ask_doubts_section(pipeline, is_gemini=is_gemini)


if __name__ == "__main__":
    main()
