#!/usr/bin/env python3
"""
yt_assistant.py — multilingual RAG assistant for YouTube videos.

Single-file, production-shaped rewrite of `youtube-ai-assistant.ipynb`.
Give it a YouTube URL (or video id); it builds a persistent per-video index of
the transcript with per-chunk timestamps, then lets you chat with the video —
asking and receiving answers in ANY language (English, Devanagari Hindi,
Romanized Hinglish, or any other language the transcript/LLM supports).
Every answer cites [mm:ss] timestamps into the video.

Design choices (and why):

* Vector store — Chroma via `langchain-chroma` (NOT the deprecated
  `langchain-community` wrapper): local, persistent on disk per video, no
  server/keys/billing, supports metadata and MMR retrieval. Hosted DBs
  (Pinecone/Qdrant) need infrastructure nobody asked for in a local
  assistant; FAISS persistence is clunkier. Chroma is the sweet spot here.
* Embeddings — sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2:
  maps 50+ languages into ONE shared vector space, so a question asked in
  Hindi retrieves English chunks (and vice-versa). Runs locally, free.
  (Upgrade option: paraphrase-multilingual-mpnet-base-v2 via --embed-model.)
* LLM — Groq free tier (default qwen/qwen3.8-27b): fast, strong multilingual
  output including Devanagari, swappable via --model / GROQ_MODEL.
  temperature=0.0 — grounded QA must not fantasize.
* Chunking — custom timestamp-aware builder: every chunk keeps the [start,end]
  seconds it covers (a plain text splitter throws timing away).
* Retrieval — MMR (diversity-aware): overlapping chunks are near-duplicates;
  plain similarity would fill the context with repeated text.
* Multi-turn — follow-ups are rewritten into a standalone search question
  first ("explain that further" -> what "that" was), then retrieved.
* Streaming — tokens print as they arrive; hidden reasoning blocks emitted by
  reasoning models are filtered from the visible output.

Usage
-----
  python yt_assistant.py <youtube-url-or-id>                       # interactive
  python yt_assistant.py https://youtu.be/YOUR_VIDEO_ID --ask "..."   # one shot
  python yt_assistant.py <id> --ask-file questions.txt              # batch

With NO arguments the app reuses the video you indexed last (stored in
chroma_db/.last_video); the very first launch asks for the URL interactively.
Note for Windows: '#!/usr/bin/env python3' on line 1 is a Unix shebang, not a
command — run the file with 'python yt_assistant.py ...'.

Interactive commands:  /video <url-or-id>   switch video (index auto-built)
                       /reset               clear conversation history
                       /quit                exit
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import httpx
import urllib3.util.connection as urllib3_connection
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent


def cache_base() -> Path:
    """Writable root: project folder locally, temp folder on read-only hosts."""
    probe = BASE_DIR / ".write_test"
    try:
        probe.touch()
        probe.unlink()
        return BASE_DIR
    except OSError:
        root = Path(tempfile.gettempdir()) / "yt_assistant"
        root.mkdir(parents=True, exist_ok=True)
        return root


# This network resolves IPv6 first but cannot route it; without this, every
# YouTube/Groq HTTP call waits ~20s before falling back to IPv4.
urllib3_connection.allowed_gai_family = lambda: socket.AF_INET

try:
    from youtube_transcript_api import (
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
        VideoUnplayable,
        IpBlocked,
        RequestBlocked,
        AgeRestricted,
        CouldNotRetrieveTranscript,
        YouTubeTranscriptApi,
    )
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_groq import ChatGroq
except ImportError:
    sys.exit("Missing dependencies — run:  pip install -r requirements.txt")

try:  # `groq` rides along with langchain-groq; used for typed retry handling
    from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
    _RETRYABLE: tuple = (RateLimitError, APIConnectionError, APITimeoutError)
except ImportError:
    APIStatusError = None
    _RETRYABLE = ()

# Groq HTTP status codes worth retrying with backoff (free tier hits 429 a lot).
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 520, 522}

# Assembled from parts so no raw tag-like literal ever appears in this source.
THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "<" + "/think" + ">"

# ---------------------------------------------------------------------------
# Configuration (env vars -> CLI flags -> defaults)
# ---------------------------------------------------------------------------

DEFAULT_TRANSCRIPT_LANGS = "en,hi"   # 'en' also matches 'en-US' style variants
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_K = 6                        # excerpts fed to the LLM (notebook had k=4)
DEFAULT_FETCH_K = 24                 # MMR candidate pool (>= 3x k)
MMR_LAMBDA = 0.5                     # 1.0 = pure relevance, 0.0 = pure diversity
DEFAULT_MODEL = "qwen/qwen3.8-27b"   # Groq free tier; alternatives: openai/gpt-oss-120b
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_HISTORY_TURNS = 6                # Q/A turns replayed into the prompt

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You answer questions about a YouTube video, using ONLY the
transcript excerpts below. Each excerpt starts with a [mm:ss-mm:ss] timestamp
range in the video.

GROUNDING (strict):
1. Use ONLY the transcript excerpts. Do NOT use outside knowledge, even when
   confident about a fact (tool names, services, statistics).
2. If the excerpts don't contain the answer, say briefly what's missing —
   never guess, never invent structure (tables, tools, examples).
3. Cite timestamps: whenever a sentence states a fact from an excerpt,
   reference it inline as [mm:ss] using the earliest timestamp of that
   excerpt.

LANGUAGE (match the user's QUESTION language AND script exactly):
- English question -> answer in English.
- Devanagari question (e.g. kya hai?) -> answer in Devanagari.
- Romanized Hindi question (e.g. 'bare me bataiye') -> answer in Romanized
  Hinglish; NEVER switch it to Devanagari.
- Any other language/script -> answer in that same language and script.
Keep technical terms (LLMOps, CI/CD, ...) as-is; timestamp citations always
stay in the [mm:ss] format."""),
    MessagesPlaceholder("history", optional=True),
    ("human", "TRANSCRIPT EXCERPTS (the only permitted source):\n{context}\n\n"
              "{question}"),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You rewrite a chat FOLLOW-UP question so it can be searched on
its own. Use the conversation below ONLY to resolve pronouns and ellipsis
("it", "that role", "explain further"). Never answer the question. Never add
information. Keep the user's language AND script (Devanagari stays Devanagari,
Romanized stays Romanized). Reply with ONLY the rewritten question.

CONVERSATION:
{history}"""),
    ("human", "{question}"),
])


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _mmss(seconds: float) -> str:
    """123.0 -> '2:03'."""
    total = max(0, int(round(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"


def _retryable(exc: BaseException) -> bool:
    """True for exceptions worth retrying (Groq 429s, transient network)."""
    if isinstance(exc, _RETRYABLE):
        return True
    if APIStatusError is not None and isinstance(exc, APIStatusError):
        return getattr(exc, "status_code", None) in RETRYABLE_STATUS
    text = str(exc).lower()
    return any(tag in text for tag in ("429", "rate limit", "rate-limit",
                                       "timeout", "timed out", "too many requests",
                                       "temporarily", "overloaded", "connection"))


def with_retry(fn, what: str, tries: int = 4, base_wait: float = 4.0):
    """Run fn(); retry transient errors with linear backoff (free-tier 429s)."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == tries or not _retryable(exc):
                raise
            wait = base_wait * attempt
            print(f"\n[retry {what}] {type(exc).__name__} "
                  f"(transient) — retry {attempt}/{tries - 1} in {wait:.0f}s",
                  flush=True)
            time.sleep(wait)


def strip_think(text: str) -> str:
    """Remove hidden reasoning blocks some reasoning models emit."""
    pattern = re.escape(THINK_OPEN) + r".*?(" + re.escape(THINK_CLOSE) + r"|$)"
    return re.sub(pattern, "", text, flags=re.S).strip()


def parse_video_id(text: str) -> str:
    """Accept a bare id or any common YouTube URL shape; return the 11-char id."""
    s = (text or "").strip()
    if not s:
        raise ValueError("no video given — pass a YouTube URL or video id")
    m = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/|/v/)([\w-]{11})", s, re.I)
    if m:
        return m.group(1)
    if re.fullmatch(r"[\w-]{11}", s):
        return s
    raise ValueError(
        f"could not read a video id out of {s!r}\n"
        "accepted: bare 11-char id, youtube.com/watch?v=..., youtu.be/..., "
        "shorts/..., embed/...")
  

def ensure_hf_home() -> str:
    """
    Resolve the HuggingFace cache WITHOUT hardcoding a drive path (the notebook
    wrote os.environ['HF_HOME'] = 'D:/huggingface', which breaks elsewhere).
    Priority: existing HF_HOME (incl. .env) > project-local ./hf_cache.
    """
    hf = os.environ.get("HF_HOME")
    if hf:
        return hf
    fallback = cache_base() / "hf_cache"
    fallback.mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(fallback)
    print(f"[env] HF_HOME not set — using {fallback} "
          f"(set HF_HOME in .env to reuse an existing model cache)")
    return str(fallback)


# ---------------------------------------------------------------------------
# "Last video" memory — lets `python yt_assistant.py` (no args) just work
# ---------------------------------------------------------------------------

def _last_video_path(args) -> Path:
    return Path(args.index_dir) / ".last_video"


def remember_video(args, video_id: str) -> None:
    """Record the video whose index we just opened (used by the no-arg launch)."""
    try:
        _last_video_path(args).write_text(video_id, encoding="utf-8")
    except OSError:
        pass


def recall_video(args):
    """Return the last successfully indexed video id, or None."""
    try:
        # utf-8-sig: tolerate a BOM from Windows editors / other writers.
        text = _last_video_path(args).read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    return text if re.fullmatch(r"[\w-]{11}", text) else None


# ---------------------------------------------------------------------------
# Transcript ingestion (timestamp-aware)
# ---------------------------------------------------------------------------

def get_transcript(video_id: str, prefer: str = DEFAULT_TRANSCRIPT_LANGS):
    """
    Fetch the best transcript for a video; return (units, language, generated)
    where units = [(text, start_sec, end_sec)] — the timestamps the old
    notebook threw away.

    Preference order: raw transcript in a `prefer` language -> auto-translated
    transcript into the first preferred language -> whatever exists.
    """
    api = YouTubeTranscriptApi()
    try:
        transcript_list = api.list(video_id)
    except TranscriptsDisabled:
        raise SystemExit(
            f"Video {video_id} has no captions at all.\n"
            "  Options: pick another video, or add a Whisper fallback "
            "(yt-dlp + faster-whisper) for subtitle-less videos.")
    except VideoUnavailable:
        raise SystemExit(f"Video {video_id} is unavailable "
                         "(removed, private, or region-locked).")
    except AgeRestricted:
        raise SystemExit(f"Video {video_id} is age-restricted — captions can't "
                         "be read anonymously. Pick another video.")
    except (IpBlocked, RequestBlocked):
        raise SystemExit("YouTube refused the transcript request "
                         "(IP blocked / bot check). Retry in a few minutes "
                         "or from another network.")
    except VideoUnplayable as exc:
        raise SystemExit(f"Video {video_id} can't be played ({exc!s}).")
    except CouldNotRetrieveTranscript as exc:  # generic fetch error
        raise SystemExit(f"Could not retrieve transcript ({type(exc).__name__}:"
                         f"{exc!s}). Check your connection and retry.")
    except Exception as exc:
        raise SystemExit(f"Transcript fetch failed: {exc!r}\n"
                         "  Check your connection; YouTube sometimes rejects "
                         "datacenter/VPN IPs — retry from another network.")

    available = [t.language_code for t in transcript_list]
    wanted = [c.strip().lower() for c in (prefer or "").split(",") if c.strip()]

    chosen = None
    if wanted:  # exact or variant match ('en' matches 'en-US', etc.)
        try:
            chosen = transcript_list.find_transcript(wanted)
        except NoTranscriptFound:
            pass
    if chosen is None and wanted:  # auto-translation fallback, if offered
        for source in transcript_list:
            if source.is_translatable:
                try:
                    chosen = source.translate(wanted[0])
                    break
                except Exception:
                    continue
    if chosen is None:  # last resort: any existing transcript
        try:
            chosen = transcript_list.find_transcript(available)
        except NoTranscriptFound:
            raise SystemExit(f"No transcript found for {video_id} "
                             f"(available: {available or 'none'}).")

    fetched = chosen.fetch()
    units = []
    for snippet in fetched:
        text = " ".join(str(snippet.text).split())
        if not text:
            continue
        start = float(snippet.start)
        duration = float(getattr(snippet, "duration", 0) or 0)
        units.append((text, start, start + duration))
    if not units:
        raise SystemExit(f"Transcript for {video_id} ({chosen.language_code}) "
                         "came back empty.")
    return units, chosen.language_code, bool(getattr(chosen, "is_generated", False))


def build_chunk_documents(units, video_id: str, chunk_size: int, overlap: int,
                          language: str) -> list[Document]:
    """
    Group transcript units into ~chunk_size-character chunks while preserving
    the [start, end] seconds each chunk covers. Overlap works on whole caption
    units, so chunk boundaries never cut inside a caption, and every chunk's
    metadata can be turned back into a clickable [mm:ss] citation.
    """
    docs: list[Document] = []
    buf: list[str] = []            # caption texts of the current chunk
    buf_len = 0
    chunk_start = units[0][1] if units else 0.0
    n_units = len(units)

    for i, (text, start, end) in enumerate(units):
        if not buf:                # fresh chunk -> its start = first unit's time
            chunk_start = start
        buf.append(text)
        buf_len += len(text) + 1

        if buf_len < chunk_size and i != n_units - 1:
            continue

        docs.append(Document(
            page_content=" ".join(buf),
            metadata={
                "video_id": video_id,
                "language": language,
                "start": round(chunk_start, 2),
                "end": round(end, 2),
                "chunk_index": len(docs),
            },
        ))

        # Seed the next chunk with trailing units that fit in `overlap` chars —
        # this is the overlap, applied on caption boundaries (not mid-caption).
        seed_begin = i + 1
        tail_len = 0
        for j in range(i, -1, -1):
            if units[j][1] < chunk_start:   # reached the emitted chunk's first unit
                break
            unit_len = len(units[j][0]) + 1
            if tail_len + unit_len > overlap:
                break
            tail_len += unit_len
            seed_begin = j

        buf = [units[j][0] for j in range(seed_begin, i + 1)]
        buf_len = sum(len(t) + 1 for t in buf)
        if buf:
            chunk_start = units[seed_begin][1]

    return docs


def format_docs(docs) -> str:
    """Render retrieved chunks as timestamped excerpts for the prompt."""
    blocks = [f"[{_mmss(d.metadata['start'])}-{_mmss(d.metadata['end'])}] "
              f"{d.page_content.strip()}" for d in docs]
    return "\n\n".join(blocks) or "(no excerpts retrieved)"


# ---------------------------------------------------------------------------
# Embeddings — torch backend with automatic ONNX (fastembed) fallback
# ---------------------------------------------------------------------------
# Why the fallback exists: on some Windows machines an Application Control
# policy (Smart App Control / WDAC) blocks PyTorch's DLLs with
# "An Application Control policy has blocked this file ... torch_python.dll".
# fastembed runs the SAME multilingual sentence-transformers models through
# ONNX (onnxruntime), so retrieval quality is unchanged without torch.

FASTEMBED_HINT = "pip install fastembed"


class FastEmbedEmbeddings(Embeddings):
    """ONNX (fastembed) implementation of LangChain's Embeddings interface."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL):
        from fastembed import TextEmbedding
        self.model_name = model_name
        self._model = TextEmbedding(
            model_name=model_name, cache_dir=str(cache_base() / "models")
        )
        self._e5_prefixes = "e5" in model_name.lower()

    def embed_documents(self, texts):
        prepared = [f"passage: {t}" if self._e5_prefixes else t for t in texts]
        return [list(map(float, vec)) for vec in self._model.embed(prepared)]

    def embed_query(self, text):
        if self._e5_prefixes:
            vec = next(iter(self._model.query_embed(f"query: {text}")))
        else:
            vec = next(iter(self._model.embed([text])))
        return list(map(float, vec))


def create_embeddings(model_name: str | None = None, backend: str = "auto"):
    """
    Build the embeddings object; returns (embeddings, resolved_backend,
    resolved_model). `auto` tries sentence-transformers (torch) first and
    falls back to fastembed (ONNX) when torch can't load — e.g. Smart App
    Control blocking torch DLLs.
    """
    model = (model_name or DEFAULT_EMBED_MODEL).strip()
    backend = (backend or "auto").strip().lower()

    if backend in ("auto", "sentence-transformers", "st", "torch"):
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            return (HuggingFaceEmbeddings(model_name=model),
                    "sentence-transformers", model)
        except Exception as exc:
            if backend != "auto":
                raise SystemExit(
                    f"sentence-transformers backend failed for {model!r}: "
                    f"{type(exc).__name__}: {exc}\n"
                    f"  Try --embed-backend fastembed (ONNX), or fix the "
                    f"torch / Application Control issue.")
            print(f"[embed] sentence-transformers/torch unavailable "
                  f"({type(exc).__name__}) — falling back to ONNX/fastembed")
    if backend in ("auto", "fastembed", "onnx"):
        try:
            return FastEmbedEmbeddings(model), "fastembed", model
        except Exception as exc:
            raise SystemExit(
                f"fastembed backend failed for {model!r}: "
                f"{type(exc).__name__}: {exc}\n"
                f"  Install it ({FASTEMBED_HINT}) or pick a supported model "
                f"via --embed-model (default: {DEFAULT_EMBED_MODEL}).")
    raise SystemExit(f"unknown embedding backend {backend!r} "
                     f"(use: auto, sentence-transformers, fastembed)")


def make_embeddings(args):
    """create_embeddings() + record the resolved backend/model on args so the
    index config hash reflects exactly what produced the vectors."""
    embeddings, backend, model = create_embeddings(args.embed_model,
                                                   args.embed_backend)
    args.embed_backend, args.embed_model = backend, model
    return embeddings


# ---------------------------------------------------------------------------
# Vector store (Chroma) — persistent per video, self-invalidating on config change
# ---------------------------------------------------------------------------

def index_config_hash(args) -> str:
    """Anything that changes retrieval behaviour invalidates the index."""
    payload = {
        "schema": 4,
        "embed_model": args.embed_model,
        "embed_backend": args.embed_backend,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "lang_pref": args.lang,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def get_vector_store(args, video_id: str, embeddings) -> tuple[Chroma, str]:
    """
    Load the per-video Chroma index, or (re)build it from the transcript.
    Returns (store, transcript_language).

    meta.json inside the index folder stores the configuration hash, so a
    silently-stale index (chunk size / embedding model / language changed) is
    detected and rebuilt automatically — the exact footgun the notebook only
    warned about in a comment.
    """
    index_dir = Path(args.index_dir) / video_id
    meta_path = index_dir / "meta.json"
    want_hash = index_config_hash(args)

    meta = None
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = None

    if index_dir.exists():
        if not args.fresh and meta and meta.get("hash") == want_hash:
            store = Chroma(persist_directory=str(index_dir),
                           embedding_function=embeddings)
            print(f"[index] {video_id}: loaded {meta.get('chunk_count', '?')} "
                  f"chunks (transcript '{meta.get('language')}', built "
                  f"{meta.get('built_at', '?')})")
            return store, str(meta.get("language", "?"))
        reason = ("--fresh was requested" if args.fresh
                  else "config changed (chunk size / embeddings / language)"
                  if meta else "index dir present but meta.json missing/invalid")
        print(f"[index] {video_id}: rebuilding — {reason}")
        shutil.rmtree(index_dir, ignore_errors=True)

    units, language, generated = get_transcript(video_id, args.lang)
    docs = build_chunk_documents(units, video_id, args.chunk_size,
                                 args.chunk_overlap, language)
    index_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory=str(index_dir),
        ids=[f"{video_id}:{i}" for i in range(len(docs))],  # deterministic ids -> reruns never duplicate
    )
    meta = {
        "hash": want_hash,
        "chunk_count": len(docs),
        "language": language,
        "auto_captions": generated,
        "embed_model": args.embed_model,
        "embed_backend": args.embed_backend,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    caption_note = " (auto captions)" if generated else ""
    print(f"[index] {video_id}: built {len(docs)} chunks from '{language}'"
          f"{caption_note} -> {index_dir}")
    return store, language


# ---------------------------------------------------------------------------
# LLM + QA layer
# ---------------------------------------------------------------------------

def make_llm(args) -> ChatGroq:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY missing — put it in .env "
                         "(see .env.example). Get one at https://console.groq.com")
    # local_address forces IPv4 here too; one client is reused across questions.
    client = httpx.Client(
        transport=httpx.HTTPTransport(local_address="0.0.0.0"), timeout=60
    )
    return ChatGroq(model=args.model, temperature=args.temperature,
                    api_key=key, http_client=client)


def history_messages(history, turns: int = MAX_HISTORY_TURNS) -> list[BaseMessage]:
    msgs = []
    for q, a in history[-turns:]:
        msgs.append(HumanMessage(content=q))
        msgs.append(AIMessage(content=a))
    return msgs


def condense_question(llm: ChatGroq, history, question: str) -> str:
    """
    Rewrite a follow-up ("what about testing there?") into a standalone search
    query, preserving the user's language and script.
    """
    hist_text = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
    msgs = CONDENSE_PROMPT.invoke(
        {"history": hist_text, "question": question}).to_messages()
    resp = with_retry(lambda: (llm | StrOutputParser()).invoke(msgs),
                      "query rewrite")
    rewritten = strip_think(resp).strip().strip('"').strip()
    return rewritten or question


class ThinkFilter:
    """
    Streaming filter that drops hidden reasoning blocks delivered token-by-token.
    delivered token-by-token. Chars are held back while they could still be
    part of a start/end tag, so tags split across streamed tokens are caught.
    """
    HOLD = len(THINK_OPEN)  # chars buffered while watching for a tag start

    def __init__(self):
        self.buf = ""
        self.hiding = False

    def feed(self, text: str) -> str:
        out = ""
        for ch in text:
            if self.hiding:
                self.buf += ch
                if self.buf.endswith(THINK_CLOSE):
                    self.buf, self.hiding = "", False
                elif len(self.buf) > 256:  # safety cap; keep the close tag findable
                    self.buf = self.buf[-len(THINK_CLOSE):]
            else:
                self.buf += ch
                if self.buf.endswith(THINK_OPEN):
                    out += self.buf[:-len(THINK_OPEN)]  # emit chars before the tag
                    self.buf, self.hiding = "", True
                elif len(self.buf) > self.HOLD:
                    out += self.buf[:len(self.buf) - self.HOLD]
                    self.buf = self.buf[-self.HOLD:]
        return out

    def flush(self) -> str:
        rest, self.buf = self.buf, ""
        return "" if self.hiding else rest


def stream_answer(llm: ChatGroq, messages) -> str:
    """Stream tokens to the console as they arrive; return the shown text."""
    flt = ThinkFilter()
    parts: list[str] = []
    try:
        for piece in llm.stream(messages):
            text = getattr(piece, "content", None)
            if not text:
                continue
            out = flt.feed(text)
            if out:
                parts.append(out)
                print(out, end="", flush=True)
    finally:
        tail = flt.flush()
        if tail:
            parts.append(tail)
            print(tail, end="", flush=True)
        print(flush=True)
    return "".join(parts).strip()


def ask(store: Chroma, llm: ChatGroq, args, history, question: str) -> None:
    """One full RAG turn: rewrite (maybe) -> retrieve -> answer -> remember."""
    search_question = question
    if history:
        try:
            rewritten = condense_question(llm, history, question)
            if rewritten != question:
                search_question = rewritten
                print(f"[condense] {search_question}")
        except Exception as exc:
            print(f"[warn] follow-up rewrite failed ({type(exc).__name__}) "
                  f"— retrieving with the raw question")

    retriever = store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": min(args.k, args.fetch_k),
            "fetch_k": args.fetch_k,
            "lambda_mult": MMR_LAMBDA,
        },
    )
    try:
        docs = retriever.invoke(search_question)
    except Exception as exc:
        print(f"[error] retrieval failed: {type(exc).__name__}: {exc}")
        return

    msgs = ANSWER_PROMPT.invoke({
        "history": history_messages(history),
        "context": format_docs(docs),
        "question": question,
    }).to_messages()

    print("Assistant> ", end="", flush=True)
    try:
        answer = stream_answer(llm, msgs)
    except Exception as exc:
        print(f"\n[error] LLM stream failed: {type(exc).__name__}: {exc}")
        return
    if answer:
        history.append((question, answer))
    if args.show_sources and docs:
        spans = ", ".join(_mmss(d.metadata["start"]) for d in docs)
        print(f"[sources] {spans}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class _HelpFmt(argparse.ArgumentDefaultsHelpFormatter,
                argparse.RawDescriptionHelpFormatter):
    pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="yt_assistant.py",
        description="Chat with a YouTube video in any language — grounded in "
                    "its transcript, with timestamp citations.",
        formatter_class=_HelpFmt,
        epilog="""examples:
  python yt_assistant.py https://www.youtube.com/watch?v=YOUR_VIDEO_ID        (interactive)
  python yt_assistant.py YOUR_VIDEO_ID --ask "Tell me about LLMOps"           (one shot)
  python yt_assistant.py YOUR_VIDEO_ID --ask-file test_questions.txt          (batch)

inside the interactive loop: /video <url|id>   /reset   /quit
""",
    )
    p.add_argument("video", nargs="?", help="YouTube URL or 11-char video id")
    p.add_argument("--ask", metavar="Q", help="ask one question, print answer, exit")
    p.add_argument("--ask-file", metavar="FILE",
                   help="one question per line (UTF-8); ask all with shared history, exit")
    p.add_argument("--lang", default=DEFAULT_TRANSCRIPT_LANGS,
                   help="preferred transcript languages (comma separated)")
    p.add_argument("--k", type=int, default=DEFAULT_K, help="excerpts per answer")
    p.add_argument("--fetch-k", type=int, default=DEFAULT_FETCH_K, help="MMR candidate pool")
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                   help="chunk size in characters")
    p.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
                   help="chunk overlap in characters")
    p.add_argument("--model", default=os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
                   help="Groq chat model")
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL",
                                                           DEFAULT_EMBED_MODEL),
                   help="sentence-transformers embedding model")
    p.add_argument("--embed-backend", default=os.environ.get("EMBED_BACKEND", "auto"),
                   choices=("auto", "sentence-transformers", "fastembed"),
                   help="embedding runtime: auto tries torch then falls back to "
                        "ONNX/fastembed (useful when Application Control blocks torch)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--index-dir", default=str(cache_base() / "chroma_db"))
    p.add_argument("--fresh", action="store_true", help="force index rebuild")
    p.add_argument("--show-sources", action="store_true",
                   help="print retrieved excerpt timestamps after each answer")
    p.set_defaults(_parser=p)
    return p.parse_args(argv)


def run_history_mode(args, video_id: str, questions) -> int:
    """Non-interactive: build (or load) the index once, ask each question."""
    llm = make_llm(args)  # validate the API key BEFORE touching YouTube
    embeddings = make_embeddings(args)
    store, _ = get_vector_store(args, video_id, embeddings)
    remember_video(args, video_id)
    history: list = []
    for question in questions:
        question = question.strip()
        if not question:
            continue
        print(f"You> {question}")
        ask(store, llm, args, history, question)
    return 0


def interactive(args, video_id: str) -> int:
    embeddings = make_embeddings(args)
    llm = make_llm(args)
    store, _ = get_vector_store(args, video_id, embeddings)
    remember_video(args, video_id)
    history: list = []
    print("Commands: /video <url|id>   /reset   /quit   (Ctrl+C exits)\n",
          flush=True)

    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        command = question.split(maxsplit=1)
        keyword = command[0].lower()
        if keyword in ("/quit", "/exit", "quit", "exit"):
            return 0
        if keyword == "/reset":
            history.clear()
            print("[chat] conversation history cleared")
            continue
        if keyword == "/video":
            if len(command) < 2:
                print("[chat] usage: /video <youtube-url-or-id>")
                continue
            try:
                video_id = parse_video_id(command[1])
            except ValueError as exc:
                print(f"[chat] {exc}")
                continue
            store, _ = get_vector_store(args, video_id, embeddings)
            remember_video(args, video_id)
            history.clear()
            print(f"[chat] switched to {video_id} (history cleared)")
            continue
        if keyword.startswith("/"):
            print("[chat] commands: /video <url|id>, /reset, /quit")
            continue
        ask(store, llm, args, history, question)


def main(argv=None) -> int:
    load_dotenv()                      # cwd's .env ...
    load_dotenv(BASE_DIR / ".env")     # ... and the project .env, wherever cwd is
    try:                               # safe UTF-8 output, even when piped
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    ensure_hf_home()

    args = parse_args(argv)
    args.fetch_k = max(args.fetch_k, args.k)

    if not args.video:
        last = recall_video(args)
        if last:
            print(f"[config] no video argument — reusing last video {last} "
                  "(pass a URL or ID to switch videos)")
            args.video = last
        elif sys.stdin.isatty():  # real terminal -> just ask
            try:
                args.video = input("YouTube URL or video id (empty = exit)> ").strip()
            except (EOFError, KeyboardInterrupt):
                args.video = ""
        if not args.video:
            args._parser.print_usage()
            print(
                "\nno video given. Examples:\n"
                '  python yt_assistant.py https://www.youtube.com/watch?v=YOUR_VIDEO_ID\n'
                '  python yt_assistant.py YOUR_VIDEO_ID --ask "Tell me about LLMOps"\n'
                "  python yt_assistant.py YOUR_VIDEO_ID --ask-file test_questions.txt\n"
                "  (run  python yt_assistant.py --help  for all options)"
            )
            return 2

    try:
        video_id = parse_video_id(args.video)
    except ValueError as exc:
        print(f"[error] {exc}")
        return 2

    print(f"[config] video={video_id}  model={args.model}  "
          f"embed={args.embed_model.rsplit('/', 1)[-1]}  k={args.k}")

    if args.ask_file:
        questions = [line.strip() for line in
                     Path(args.ask_file).read_text(encoding="utf-8").splitlines()
                     if line.strip()]
        if not questions:
            print(f"[error] no questions found in {args.ask_file}")
            return 2
        return run_history_mode(args, video_id, questions)
    if args.ask:
        return run_history_mode(args, video_id, [args.ask])
    return interactive(args, video_id)


if __name__ == "__main__":
    sys.exit(main())
