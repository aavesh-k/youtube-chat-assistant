#!/usr/bin/env python3
"""
app.py — Streamlit UI for yt_assistant.py.

Run with:

    streamlit run app.py

All retrieval / generation logic lives in `yt_assistant.py`; this file only
wires it to widgets: paste a YouTube URL, chat in any language, get answers
with clickable [mm:ss] citations that jump straight into the video.
"""

import argparse
import json
import os
import re
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

import yt_assistant as yta

BASE_DIR = Path(__file__).resolve().parent

load_dotenv()                      # cwd .env ...
load_dotenv(BASE_DIR / ".env")     # ... and the project .env, wherever cwd is

st.set_page_config(
    page_title="YouTube Assistant",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="expanded",
)

_TS_RE = re.compile(r"\[(\d{1,3}):(\d{2})\]")

EMBED_CHOICES = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # fast default
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # better, slower
]

EMBED_BACKENDS = ["auto", "sentence-transformers", "fastembed"]


# ---------------------------------------------------------------------------
# Streamlit-cached resources (loaded once per process, not per rerun)
# ---------------------------------------------------------------------------

def _args_for(video_id: str, **settings) -> argparse.Namespace:
    """
    Adapter: yt_assistant's functions read a CLI-style Namespace; the sidebar
    widgets provide the same fields. Fresh index build is requested only when
    the "Rebuild index" button was clicked (rebuild_counter > 0).
    """
    return argparse.Namespace(
        video=video_id,
        index_dir=str(Path(settings["index_dir"])),
        embed_model=settings["embed_model"],
        embed_backend=settings.get("embed_backend", "auto"),
        chunk_size=int(settings["chunk_size"]),
        chunk_overlap=int(settings["chunk_overlap"]),
        lang=settings["lang"],
        k=int(settings["k"]),
        fetch_k=max(24, int(settings["k"]) * 3),
        model=settings["model"],
        temperature=0.0,
        fresh=bool(settings["rebuild_counter"]),
        show_sources=True,
        ask=None,
        ask_file=None,
    )


@st.cache_resource(show_spinner=False)
def load_embeddings(model_name: str, backend: str):
    """(embeddings, resolved_backend, resolved_model) — torch or ONNX fallback."""
    return yta.create_embeddings(model_name, backend)


@st.cache_resource(show_spinner=False)
def load_llm(model: str, temperature: float):
    # yt_assistant already forces IPv4 for requests; do the same for httpx.
    client = httpx.Client(
        transport=httpx.HTTPTransport(local_address="0.0.0.0"), timeout=60
    )
    return ChatGroq(model=model, temperature=temperature,
                    api_key=os.environ.get("GROQ_API_KEY"), http_client=client)


@st.cache_resource(show_spinner=False)
def load_store(video_id: str, index_dir: str, embed_model: str,
               embed_backend: str, chunk_size: int, chunk_overlap: int,
               lang: str, rebuild_counter: int):
    """
    Cached per (video, settings) — the meta.json hash inside
    yt_assistant.get_vector_store already guards against stale indexes.
    rebuild_counter forces a manual rebuild via the sidebar button.

    Returns (store, transcript_language, resolved_backend, resolved_model).
    """
    embeddings, resolved_backend, resolved_model = load_embeddings(
        embed_model, embed_backend)
    args = _args_for(video_id, index_dir=index_dir,
                     embed_model=resolved_model,
                     embed_backend=resolved_backend,
                     chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                     lang=lang, k=6, model="x", rebuild_counter=rebuild_counter)
    store, language = yta.get_vector_store(args, video_id, embeddings)
    return store, language, resolved_backend, resolved_model


def read_index_meta(video_id: str, index_dir: str):
    path = Path(index_dir) / video_id / "meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def linkify_citations(text: str, video_id: str) -> str:
    """Turn every bare [02:03] into a link that opens the video at that second."""
    def sub(m):
        seconds = int(m.group(1)) * 60 + int(m.group(2))
        return (f"[{m.group(1)}:{m.group(2)}]"
                f"(https://youtu.be/{video_id}?t={seconds})")

    return _TS_RE.sub(sub, text)


def history_pairs() -> list[tuple[str, str]]:
    """conversation messages -> (question, answer) pairs for the prompt."""
    msgs = st.session_state.get("messages", [])
    pairs, i = [], 0
    while i < len(msgs):
        if msgs[i]["role"] == "user" and i + 1 < len(msgs) \
                and msgs[i + 1]["role"] == "assistant":
            pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))
            i += 2
            continue
        i += 1
    return pairs


def stream_llm(llm, messages):
    """Generator for st.write_stream with reasoning-block filtering."""
    flt = yta.ThinkFilter()
    parts: list[str] = []
    error: str | None = None
    try:
        for piece in llm.stream(messages):
            text = getattr(piece, "content", None)
            if not text:
                continue
            out = flt.feed(text)
            if out:
                parts.append(out)
                yield out
    except Exception as exc:  # Groq 429s, timeouts, ...
        error = f"{type(exc).__name__}: {exc}"
        yield "\n\n⚠️ **Generation stopped** — "
        yield f"`{error}`  \nRetry by asking again (transient errors are usually rate limits)."
    tail = flt.flush()
    if tail:
        parts.append(tail)
        yield tail


def set_video_in_state(video_id: str) -> None:
    """Reset the chat when the video under discussion changes."""
    if st.session_state.get("video_id") != video_id:
        st.session_state.video_id = video_id
        st.session_state.messages = []


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

# env / model caches ---------------------------------------------------------
yta.ensure_hf_home()
if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Put it in `.env` and restart the app.")
    st.stop()

# sidebar --------------------------------------------------------------------
with st.sidebar:
    st.title("🎬 YouTube Assistant")
    st.caption("RAG over YouTube captions — ask in any language/script.")

    video_input = st.text_input(
        "YouTube URL or video ID",
        key="video_input_widget",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    model = st.text_input("Groq model", value=yta.DEFAULT_MODEL)
    embed_model = st.selectbox("Embedding model", EMBED_CHOICES, index=0)
    embed_backend = st.selectbox(
        "Embedding runtime", EMBED_BACKENDS, index=0,
        help="auto = try PyTorch, fall back to ONNX/fastembed if the machine "
             "blocks torch DLLs (e.g. Windows Smart App Control).")
    lang = st.text_input("Preferred caption language(s)",
                         value=yta.DEFAULT_TRANSCRIPT_LANGS,
                         help="Comma separated, e.g. en,hi — used when the "
                              "video has several. Changing it rebuilds the index.")
    k = st.slider("Excerpts per answer (k)", 2, 12, yta.DEFAULT_K)
    show_sources = st.checkbox("Show source excerpts", value=True)

    rebuild_clicked = st.button("Rebuild index (--fresh)",
                                help="Delete and rebuild this video's Chroma index.")
    if rebuild_clicked:
        st.session_state.rebuild_counter = st.session_state.get("rebuild_counter", 0) + 1

    with st.expander("How it works"):
        st.markdown(
            "1. Captions are fetched in any language (auto-translate fallback).\n"
            "2. Chunks keep their [start, end] timestamps.\n"
            "3. Multilingual embeddings put 50+ languages in one vector space.\n"
            "4. Chroma (local, per-video) + MMR retrieval.\n"
            "5. Follow-ups are rewritten against chat history.\n"
            "6. The answer mirrors your language/script and cites [mm:ss]."
        )

# video resolution -----------------------------------------------------------
video_id = None
if (video_input or "").strip():
    try:
        video_id = yta.parse_video_id(video_input)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        st.stop()
else:
    st.info("Paste a YouTube URL above to start chatting with that video.")
    st.stop()

# index ----------------------------------------------------------------------
try:
    with st.spinner("Loading / building the index…"):
        store, _, resolved_backend, resolved_model = load_store(
            video_id=video_id,
            index_dir=str(BASE_DIR / "chroma_db"),
            embed_model=embed_model,
            embed_backend=embed_backend,
            chunk_size=yta.DEFAULT_CHUNK_SIZE,
            chunk_overlap=yta.DEFAULT_CHUNK_OVERLAP,
            lang=lang,
            rebuild_counter=st.session_state.get("rebuild_counter", 0),
        )
except BaseException as exc:  # get_transcript raises SystemExit for clear cases
    message = getattr(exc, "code", None) or str(exc)
    st.error(f"Could not prepare the index:\n\n{message}")
    st.stop()

set_video_in_state(video_id)
llm = load_llm(model, 0.0)

meta = read_index_meta(video_id, str(BASE_DIR / "chroma_db"))

with st.sidebar:
    st.divider()
    st.subheader("Index status")
    st.link_button(f"Open video on YouTube", f"https://youtu.be/{video_id}")
    st.image(f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg", width="stretch")
    if meta:
        st.markdown(
            f"- **Transcript:** {meta.get('language', '?')}"
            f"{' (auto captions)' if meta.get('auto_captions') else ''}\n"
            f"- **Chunks:** {meta.get('chunk_count', '?')}\n"
            f"- **Index built:** {meta.get('built_at', '?')}\n"
            f"- **Embed model:** {meta.get('embed_model', '?').rsplit('/', 1)[-1]}\n"
            f"- **Embed runtime:** {meta.get('embed_backend', resolved_backend)}"
        )

# chat -----------------------------------------------------------------------
st.caption("Ask in ANY language — the answer mirrors your language and "
           "script, with clickable timestamp citations.")

for m in st.session_state.get("messages", []):
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            st.markdown(linkify_citations(m["content"], video_id))
            if m.get("sources") and show_sources:
                with st.expander(f"Source excerpts ({len(m['sources'])})"):
                    for s in m["sources"]:
                        st.markdown(
                            f"**[{yta._mmss(s['start'])}-{yta._mmss(s['end'])}]**"
                            f"(<https://youtu.be/{video_id}?t={int(s['start'])}>)  \n"
                            f"{s['preview']}"
                        )
        else:
            st.markdown(m["content"])

question = st.chat_input("Ask anything about this video…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        # 1) retrieval (follow-ups are rewritten into standalone queries first)
        with st.spinner("Reading the transcript…"):
            history = history_pairs()
            search_question = question
            if history:
                try:
                    search_question = yta.condense_question(llm, history, question)
                except Exception as exc:
                    st.toast(f"Follow-up rewrite failed ({type(exc).__name__}) "
                             "— using your question as-is.")
            try:
                retriever = store.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": k, "fetch_k": max(24, k * 3),
                                   "lambda_mult": yta.MMR_LAMBDA},
                )
                docs = retriever.invoke(search_question)
            except Exception as exc:
                st.error(f"Retrieval failed: {type(exc).__name__}: {exc}")
                st.stop()

        if not docs:
            answer = ("I found no excerpts matching that in this video's "
                      "transcript — try rephrasing, or another question.")
            st.write(answer)
            sources = []
        else:
            # 2) generation (streamed, reasoning blocks filtered)
            msgs = yta.ANSWER_PROMPT.invoke({
                "history": yta.history_messages(history),
                "context": yta.format_docs(docs),
                "question": question,
            }).to_messages()
            placeholder = st.empty()
            answer = placeholder.write_stream(stream_llm(llm, msgs))
            placeholder.markdown(linkify_citations(answer, video_id))
            sources = [{
                "start": float(d.metadata["start"]),
                "end": float(d.metadata["end"]),
                "preview": d.page_content.strip()[:220] + ("…" if len(d.page_content) > 220 else ""),
            } for d in docs]
            if show_sources:
                with st.expander(f"Source excerpts ({len(sources)})"):
                    for s in sources:
                        st.markdown(
                            f"**[{yta._mmss(s['start'])}-{yta._mmss(s['end'])}]**"
                            f"(<https://youtu.be/{video_id}?t={int(s['start'])}>)  \n"
                            f"{s['preview']}"
                        )

    if answer:
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources})
