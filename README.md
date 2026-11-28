# YouTube Assistant — multilingual RAG chat for any video

Ask questions about a YouTube video in **any language and script** — English,
Devanagari Hindi, Romanized Hinglish, and other transcript/LLM-supported
languages — and get the answer back **in the language and script you asked in**,
with `[mm:ss]` timestamp citations into the video.

Two-file app: **`yt_assistant.py`** holds all logic (ingestion, timestamp
chunking, Chroma index, LLM, retries) and doubles as the CLI; **`app.py`** is
the Streamlit web UI on top of it. (The legacy notebook
`youtube-ai-assistant.ipynb` is kept for reference.)

```
YouTube URL / ID
   |  youtube-transcript-api — captions in ANY language,
   |  auto-translate fallback, robust error handling
   v
timestamp-aware chunker  (700 chars / 200 overlap,
   |  every chunk keeps its [start, end] seconds + language + video_id)
   v
multilingual embeddings  paraphrase-multilingual-MiniLM-L12-v2
   |  sentence-transformers (PyTorch) or fastembed (ONNX) — same model
   |  ONE shared vector space for 50+ languages ->
   |  a question in Hindi retrieves English chunks (and vice-versa)
   v
Chroma  (langchain-chroma) — persistent per-video index
   |  chroma_db/<video_id>/  +  meta.json config hash
   |  auto-rebuilds when chunk size / embed model / language preference changes
   v
MMR retriever (k=6, diversity-aware)          chat history
   |                                          (follow-ups are rewritten into a
   v                                          standalone search question first)
grounded prompt (citations + language/script mirroring)
   |
ChatGroq qwen/qwen3.8-27b  @ temperature 0  -> streams the answer with [mm:ss]
```

## Setup

```powershell
pip install -r requirements.txt
copy .env.example .env      # then put your Groq key in .env
```

## Run

### Web UI (recommended)

```powershell
python -m streamlit run app.py     # note: python -m — see below
```

- Paste a YouTube URL in the sidebar → the index builds/loads → chat at bottom.
- Answers stream in and every `[mm:ss]` timestamp becomes a clickable link
  that opens the video at that exact moment; "Source excerpts" expanders show
  the chunks used.
- Settings live in the sidebar (Groq model, embedding model, embedding runtime,
  transcript language preference, k) — changing retrieval settings
  transparently rebuilds the index via the meta.json config hash; "Rebuild
  index" does it manually.
- On machines where an Application Control policy blocks `streamlit.exe`,
  use `python -m streamlit run app.py` (works everywhere).

### Troubleshooting: Application Control blocks PyTorch

If embeddings fail with:

```
OSError: [WinError 4551] An Application Control policy has blocked this file.
Error loading "...\torch\lib\torch_python.dll"
```

Windows Smart App Control (or a WDAC policy) is blocking PyTorch's DLLs. The
app handles this automatically: with the default runtime `auto` it falls back
to **fastembed**, which runs the *same* multilingual models through ONNX
(`onnxruntime`) without torch — retrieval quality is unchanged. To force a
runtime explicitly:

```powershell
python yt_assistant.py YOUR_VIDEO_ID --embed-backend fastembed
python yt_assistant.py YOUR_VIDEO_ID --embed-backend sentence-transformers
```

The web UI has the same choice under **Embedding runtime**. Because the runtime
is part of the index config hash, switching it rebuilds the index
automatically.

### Terminal CLI

```powershell
python yt_assistant.py https://www.youtube.com/watch?v=YOUR_VIDEO_ID   # interactive
python yt_assistant.py YOUR_VIDEO_ID --ask "Tell me about LLMOps"      # one shot
python yt_assistant.py YOUR_VIDEO_ID --ask-file test_questions.txt     # batch
```

Tip: `python yt_assistant.py` with **no arguments** reopens the video you last
indexed (stored in `chroma_db/.last_video`) — first launch asks you for the
URL instead. (`/usr/bin/env python3 …` at the top of the files is a Linux-only
shebang, never a command to type on Windows.)

Interactive commands:

| Command | Effect |
| --- | --- |
| `/video <url or id>` | switch video — its index is loaded or built automatically |
| `/reset` | clear conversation history |
| `/quit` | exit |

Useful flags: `--lang en,hi` (transcript language preference),
`--k 6` / `--fetch-k 24` (retrieval breadth), `--model`, `--embed-model`,
`--embed-backend auto|sentence-transformers|fastembed`, `--fresh` (force index
rebuild), `--show-sources`.

## Design decisions

| Component | Choice | Why |
| --- | --- | --- |
| Vector store | **Chroma** (`langchain-chroma`) | local, persistent on disk, no server/keys/billing, metadata support, MMR. Hosted DBs need infrastructure; FAISS persistence is clunkier. |
| Embeddings | **paraphrase-multilingual-MiniLM-L12-v2** | one shared space for 50+ languages → cross-lingual retrieval; runs on CPU, free. Swap to `paraphrase-multilingual-mpnet-base-v2` for a quality bump. |
| LLM | **Groq `qwen/qwen3.8-27b`**, temp 0 | free tier, fast, strong multilingual output (incl. Devanagari vs Romanized script mirroring). Any Groq model via `--model`/`GROQ_MODEL`. |
| Chunking | custom, timestamp-aware | a plain text splitter throws `[mm:ss]` away — chunks here carry the seconds they cover, so answers can cite the video. |
| Retrieval | **MMR** | overlapping chunks are near-duplicates; plain similarity fills the context with repeats. |
| Multi-turn | follow-up rewriter | "explain that further" is resolved against chat history into a standalone query (language/script preserved), then retrieved. |

## What was fixed vs. the notebook

- Hardcoded `video_id` and hardcoded questions → URL/ID input, `--ask`, and an interactive loop with `/video` switching.
- Timing thrown away at `" ".join(...)` → timestamped chunks + `[mm:ss]` citations in every answer.
- `videos without captions` → clear, actionable errors (incl. blocked-IP / age-restricted cases).
- No conversation → chat history + follow-up question rewriting.
- Naive `similarity k=4` → MMR with `k=6/fetch_k=24`.
- Prompt-only grounding + `temperature=0.2` → hardcoded no-invention rules, `temperature=0`.
- Stale-index footgun (change chunk size, keep querying old vectors) → `meta.json` config hash auto-rebuilds.
- Private `vector_store._collection.count()` → chunk counts tracked in `meta.json`.
- `langchain-community` deprecation → moved to the dedicated `langchain-chroma` package.
- Hardcoded `HF_HOME = D:/huggingface` → env-var driven (`.env`/`HF_HOME`), defaults to `./hf_cache`.
- No rate-limit handling → transient Groq errors (429/timeouts) retried with backoff.
- Notebook-only → a proper CLI you can script against.

## Remaining ideas (Tier 2/3)

- Cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) on top of MMR.
- Whisper fallback (`yt-dlp` + `faster-whisper`) for caption-less videos.
- RAGAS evaluation set; Langfuse/LangSmith observability; multi-video unified
  store; a small Gradio/Streamlit UI on top of `ask()`.

## Notes

- Linux/macOS users: remove nothing — paths are all relative; `HF_HOME` decides model cache location.
- `youtube-transcript-api` fetches public captions; respect YouTube's ToS when deploying this to many users.

## Deploy to Streamlit Community Cloud

1. Push this folder to a GitHub repo.
2. At <https://share.streamlit.io>, choose that repo, branch and `app.py`.
3. In **App settings → Secrets**, add:

   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```

4. Deploy. The app reads the key from Streamlit secrets automatically.

On the cloud, caches go to a temp folder: the first visit downloads the
~240 MB ONNX model and rebuilds each video's index; later visits are faster
within the same running container. Free-tier RAM may be tight for long videos.
