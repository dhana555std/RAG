# RAG Application

A Retrieval-Augmented Generation (RAG) application built with Python, FastAPI, LangChain, ChromaDB, local Hugging Face embeddings, a Cross-Encoder reranker and a pluggable LLM (Grok by default; Gemini and AWS Bedrock, including Amazon Nova and Anthropic Claude, also built in).

Documents are split into token-aware chunks, embedded locally and stored in a persistent ChromaDB collection. Questions are answered by retrieving the most relevant chunks, reranking them, and asking the LLM to write an answer that cites its sources.

Everything is available through a REST API (FastAPI), so documents can be loaded, added, updated and deleted one at a time, and questions can be asked programmatically (for example by an evaluation framework).

### Models in use

| | Setting | Value |
|---|---|---|
| **LLM** | `LLM_PROVIDER` / `LLM_MODEL` | AWS Bedrock, Amazon Nova Pro (`us.amazon.nova-pro-v1:0`), region `us-east-2`, temperature 0 |
| **Embedding model** | `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, reads the first 256 tokens of a chunk) |
| **Embedding device** | `EMBEDDING_DEVICE` | `cpu` |
| **Reranker model** | `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` (device `cpu`, `RERANKER_DEVICE`) |

The embedding and reranker models run locally and are downloaded from Hugging Face on first use. Only the retrieved chunk text is sent to the LLM. These are the values in the maintainer's `.env`; every one can be changed there (see [Configuration](#configuration-env)).

---

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Configuration (.env)](#configuration-env)
- [Adding an LLM provider](#adding-an-llm-provider)
- [Run the API](#run-the-api)
- [Supported file types](#supported-file-types)
- [DOCX page numbers](#docx-page-numbers)
- [Authentication](#authentication)
- [API reference](#api-reference)
- [Typical workflow](#typical-workflow)
- [Command-line Q&A (main.py)](#command-line-qa-mainpy)
- [Data and security](#data-and-security)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features

- REST API (FastAPI) protected by HTTP Basic authentication, with an auto-generated test page at `/docs`.
- **Initial load** of every supported file in the docs folder. Files already in the database are skipped, so running it again does not re-embed anything.
- **Add, update and delete a single document** without touching the rest of the database.
- **Question → answer** endpoint: retrieve, rerank, generate, and return the answer with its sources.
- Loads PDF (`.pdf`), Word (`.docx`, `.doc`), PowerPoint (`.pptx`) and plain text (`.txt`) files, recursively from the docs folder (see [Supported file types](#supported-file-types)). Every answer source reports its file name, path and page number (see [DOCX page numbers](#docx-page-numbers)).
- One bad file never stops a batch; it is reported with a reason.
- Token-aware chunking (`tiktoken`), local embeddings (Sentence Transformers), cosine distance in ChromaDB.
- Cross-Encoder reranking before generation.
- Answers grounded in the retrieved context, with `[S1]`, `[S2]` citations.

---

## How it works

### Ingestion (writes to the database)

```
File in docs folder -> read text -> split into chunks -> embed each chunk -> store in ChromaDB
```

Every chunk is stored with:

| Field | Example | Purpose |
|---|---|---|
| `doc_id` | `policies/leave.pdf` | The file's path **inside the docs folder**, with forward slashes. Same on every machine, and matches S3 keys later. |
| Chunk ID | `policies/leave.pdf::3` | `{doc_id}::{chunk number}`. Predictable, so one file's chunks can be found, replaced or deleted. |

### Question answering (reads from the database)

```
Question -> embed -> ChromaDB finds RERANK_CANDIDATES nearest chunks (default 20)
         -> Cross-Encoder reranker keeps the best top_k (default 5)
         -> the LLM writes the answer citing [S1], [S2] ...
         -> answer + sources
```

The **same embedding model** must be used for ingestion and questions, or search results are meaningless.

---

## Project structure

```text
RAG/
├── app.py                     # FastAPI app: all REST endpoints
├── auth.py                    # HTTP Basic authentication (applies to every endpoint)
├── main.py                    # Interactive command-line Q&A (no ingestion)
├── requirements.txt
├── .env.example               # Template for .env
├── .gitignore
├── README.md
├── data/                      # Git-ignored
│   ├── source/                # Your documents (never committed)
│   └── chroma_db/             # Vector database (generated)
├── ingestion/
│   ├── document_loader.py     # Find and read .pdf/.docx/.doc/.pptx/.txt files, assign doc_id
│   ├── docx_reader.py         # Split a .docx into pages (pure Python, any OS)
│   ├── pptx_reader.py         # Read a .pptx slide by slide (pure Python, any OS)
│   ├── text_chunker.py        # Token-aware chunking
│   ├── vector_store.py        # ChromaDB access, chunk IDs, list loaded files
│   ├── initial_load.py        # Initial load: every file, skipping loaded ones
│   ├── sync.py                # Sync the database with the docs folder (add/update/delete)
│   └── document_ops.py        # Add / update / delete one file
├── retrieval/
│   ├── retriever.py           # Vector search + reranking
│   ├── reranker.py            # Cross-Encoder
│   ├── citations.py           # Citation objects: file name, path, page number
│   └── query_processor.py
└── generation/
    ├── generator.py           # LLM answer with citations (provider-agnostic)
    └── llm/                   # Pluggable LLM layer (base, registry, factory, providers/)
```

---

## Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- Credentials for your LLM provider: an xAI key (Grok, the default), a Google key (Gemini) or AWS credentials with Bedrock model access (Bedrock)
- Internet access on the first run (embedding and reranker models are downloaded from Hugging Face and cached)
- LibreOffice, **required only for legacy `.doc` files**, and an optional fallback for `.docx` page numbers (see [Supported file types](#supported-file-types))

---

## Setup

All commands are run from the project root.

### Option A: uv (recommended)

uv is a fast Python package and environment manager. It is not part of FastAPI; it only sets up the environment.

**Windows (PowerShell)**
```powershell
python -m pip install uv
python -m uv venv
python -m uv pip install --python .venv -r requirements.txt
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
pip install uv
uv venv
uv pip install -r requirements.txt
source .venv/bin/activate
```

Notes:
- `uv venv` creates a `.venv` folder in the project root: an isolated environment with its own packages.
- On Windows, when uv is run as `python -m uv`, pass `--python .venv` so packages go into the project's `.venv` and not into the global Python.
- If activation is blocked on Windows, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- If the download fails with an SSL or certificate error (corporate networks), add `--native-tls` to the install command.

### Option B: pip

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Check the environment

```bash
python -c "import sys; print(sys.prefix)"
```
The path should end with `.venv`. The prompt should also show the environment name, for example `(RAG)`.

### VS Code

Install the **Python** extension (publisher: Microsoft), then:
`Ctrl+Shift+P` → **Python: Select Interpreter** → choose the entry with `.venv` (marked *Workspace*).
The status bar then shows the venv, and new terminals open inside it.

### Configure and add documents

1. Copy `.env.example` to `.env` and fill in your values (see below).
2. Put `.pdf`, `.docx`, `.doc`, `.pptx` or `.txt` files in `data/source/` (subfolders are allowed).

---

## Configuration (.env)

Create `.env` in the project root (copy `.env.example`). **Never commit it.**

> **`.env` wins over shell variables.** Values in `.env` override variables already exported in your shell, IDE run configuration or process manager, so there is one source of truth. To change a setting, edit `.env` and restart the server.

```env
# Documents and database
SOURCE_DIR=data/source
CHROMA_DIR=data/chroma_db
COLLECTION_NAME=rag_documents

# Chunking (in tokens, not characters)
CHUNK_SIZE=250
CHUNK_OVERLAP=50

# Embeddings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Retrieval and reranking
RERANK_CANDIDATES=20
TOP_K=5
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RERANKER_DEVICE=cpu

# REST API login (HTTP Basic)
API_USERNAME=admin
API_PASSWORD=change-me

# LLM. Providers: grok (default), gemini, bedrock
# LLM_PROVIDER is the provider NAME only. The model goes in LLM_MODEL.
LLM_PROVIDER=grok
LLM_MODEL=                 # blank = provider default (grok: grok-4, gemini: gemini-2.5-flash, bedrock: us.anthropic.claude-sonnet-4-5-20250929-v1:0)
LLM_TEMPERATURE=0
XAI_API_KEY=your_xai_api_key           # only when LLM_PROVIDER=grok
# GOOGLE_API_KEY=your_google_api_key   # only when LLM_PROVIDER=gemini

# Only when LLM_PROVIDER=bedrock (example: Amazon Nova Pro)
# LLM_PROVIDER=bedrock
# LLM_MODEL=us.amazon.nova-pro-v1:0
# AWS_REGION=us-east-2
# AWS_PROFILE=default                  # or the two keys below, or an IAM role
# AWS_ACCESS_KEY_ID=...
# AWS_SECRET_ACCESS_KEY=...
# AWS_SESSION_TOKEN=...                # temporary credentials only

# DOCX page numbers: auto | markers | libreoffice | none (see README)
DOCX_PAGE_MODE=auto

# Optional: only if LibreOffice is not found automatically
# LIBREOFFICE_PATH=C:/Program Files/LibreOffice/program/soffice.exe
```

| Variable | Default | Notes |
|---|---|---|
| `SOURCE_DIR` | `data/source` | Docs folder. Relative paths are resolved from the project root. |
| `CHROMA_DIR` | `data/chroma_db` | Where ChromaDB stores its files. |
| `COLLECTION_NAME` | `rag_documents` | Changing it points to a new, empty collection. |
| `CHUNK_SIZE` | `250` | **Tokens.** Keep it at or below ~250: `all-MiniLM-L6-v2` only reads the first 256 tokens of a chunk, so anything beyond that is not searchable. |
| `CHUNK_OVERLAP` | `50` | Tokens shared between neighbouring chunks. Must be smaller than `CHUNK_SIZE`. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Changing it requires deleting and rebuilding the database. |
| `EMBEDDING_DEVICE` | `cpu` | Device for the embedding model (`cpu`, `cuda`, `mps`). |
| `RERANK_CANDIDATES` | `20` | How many chunks vector search hands to the reranker. Also the maximum `top_k`. |
| `TOP_K` | `5` | Chunks used for an answer in `main.py`. The API takes `top_k` per request (default 5). |
| `DOCX_PAGE_MODE` | `auto` | How Word page numbers are determined: `auto`, `markers`, `libreoffice` or `none`. For legacy `.doc`, `none` skips page numbers and any other value uses LibreOffice. See [DOCX page numbers](#docx-page-numbers). |
| `LIBREOFFICE_PATH` | auto-detected | Full path to LibreOffice's `soffice`. Only needed if it is not on `PATH` or in its default location. Required for `.doc` files. |
| `API_USERNAME` | — | **Required.** Username for the REST API (HTTP Basic). ASCII only. |
| `API_PASSWORD` | — | **Required.** Password for the REST API. ASCII only. If either is unset, every request is refused with `500`. |
| `LLM_PROVIDER` | `grok` | Which LLM writes answers: `grok`, `gemini` or `bedrock`. See [Adding an LLM provider](#adding-an-llm-provider). |
| `LLM_MODEL` | provider default | Model name for the chosen provider (for Bedrock, a model ID or inference profile such as `us.amazon.nova-pro-v1:0`). Blank uses the provider's default. Do **not** put it in `LLM_PROVIDER` (`bedrock:model` is invalid). |
| `LLM_TEMPERATURE` | `0` | Sampling temperature. |
| `XAI_API_KEY` | — | Required when `LLM_PROVIDER=grok`. |
| `GOOGLE_API_KEY` | — | Required when `LLM_PROVIDER=gemini`. |
| `AWS_REGION` | — | Required when `LLM_PROVIDER=bedrock`. Must be a region where your account has access to the chosen model. |
| `AWS_PROFILE` | — | Optional (bedrock). Named AWS profile or SSO profile. |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN` | — | Optional (bedrock). Used when no profile or IAM role provides credentials. Leave unset (not blank) otherwise. |

Changing `CHUNK_SIZE`, `CHUNK_OVERLAP` or `EMBEDDING_MODEL` changes how chunks are made. Delete `data/chroma_db` and run the initial load again afterwards.

---

## Adding an LLM provider

The LLM layer follows the open/closed principle: adding a provider means adding a file, not editing existing code.

1. Create `generation/llm/providers/<name>.py`:

   ```python
   from generation.llm.base import LLMProvider, LLMSettings
   from generation.llm.registry import register_provider

   @register_provider
   class MyProvider(LLMProvider):
       name = "myprovider"            # value of LLM_PROVIDER
       default_model = "my-model"
       api_key_env = "MY_API_KEY"     # or None if it authenticates another way (Bedrock uses the AWS credential chain)

       def build(self, settings: LLMSettings, api_key: str):
           from my_sdk import ChatMyModel   # any LangChain chat model
           return ChatMyModel(model=settings.model, temperature=settings.temperature, api_key=api_key)
   ```

2. Add `from generation.llm.providers import myprovider` to `generation/llm/providers/__init__.py`.
3. Install its SDK, add it to `requirements.txt`, and set `LLM_PROVIDER=myprovider` and `MY_API_KEY` in `.env`.

Providers that need extra settings can read them from `settings.extra`, which holds `AWS_REGION`, `AWS_DEFAULT_REGION` and `AWS_PROFILE` when set (see `generation/llm/providers/bedrock.py`).

`generator.py`, `factory.py` and `registry.py` do not change. A provider with `api_key_env = None` skips the API-key check.

---

## Run the API

```bash
# Development (auto-restarts when you save a .py file)
python -m uvicorn app:app --reload

# Demo / server (no auto-restart)
python -m uvicorn app:app
```

Open **http://127.0.0.1:8000/docs** for the interactive test page.

- `app:app` means "the file `app.py`, the variable `app` inside it".
- `python -m uvicorn` works even when `uvicorn` is not on PATH.
- **Do not use `--reload` on a server or in production.** It is a development convenience: it runs two processes and restarts (interrupting in-flight requests) whenever code changes.
- The server listens on `127.0.0.1` (this machine only) and port `8000`.
- The embedding model, reranker and LLM client load on the first request that needs them, so that request is slower.

---

## Supported file types

| Type | Page number | How it is read |
|---|---|---|
| `.pdf` | the PDF page (`page_source: pdf`) | Text layer, page by page. Scanned PDFs without text fail (no OCR). |
| `.docx` | determined as described in [DOCX page numbers](#docx-page-numbers) | Pure Python |
| `.doc` | the page LibreOffice lays out (`page_source: libreoffice`) | Converted to PDF with LibreOffice, then read page by page. **LibreOffice must be installed.** |
| `.pptx` | the **slide number** (`page_source: slide`) | Pure Python. Slides in presentation order, with speaker notes. Slide numbers, footers and dates are skipped. Empty slides are skipped. |
| `.txt` | none (`page_number` is `null`, `page_source: none`) | Pure Python. Plain text has no pages, so none are invented. |

Files with other extensions are skipped (`skipped_unsupported`). `~$` Office lock files and hidden files are ignored.

---

## DOCX page numbers

A `.docx` file does not store its pages; pagination is worked out whenever a program renders the document. PDF page numbers are exact. For `.docx` the application tries, in order (controlled by `DOCX_PAGE_MODE`):

1. **Word's saved page markers** (`word_markers`). Word records where each page began the last time it laid out the file; explicit page breaks and next-page section breaks are counted too. Pure Python, no extra software, identical on Windows, macOS and Linux. This matches what Word shows if Word was the last program to save the file.
2. **LibreOffice** (`libreoffice`), used only when the markers are missing or unreliable, for example a file last saved by Google Docs or generated by a script. The file is converted to PDF in a temporary folder and read page by page. LibreOffice is found via `LIBREOFFICE_PATH`, then `PATH`, then the default install locations for Windows, macOS and Linux.
3. **No page number** (`none`). If neither works, the chunks have no `page_number` (`null` in the response). A missing page number is preferred to a wrong one.

| `DOCX_PAGE_MODE` | Behaviour |
|---|---|
| `auto` (default) | Steps 1, 2, 3 in order |
| `markers` | Step 1 only, otherwise no page numbers |
| `libreoffice` | Step 2 only, otherwise no page numbers |
| `none` | Never assign `.docx` page numbers |

Page numbers for `.docx` are what the chosen renderer produced; Word on another computer with different fonts could paginate slightly differently. `page_source` in each citation tells you which method was used.

Files already in the database keep the metadata they were ingested with. After upgrading or changing `DOCX_PAGE_MODE`, run `POST /ingest/sync?force=true` to refresh `.docx` page numbers.

---

## Authentication

Every endpoint requires HTTP Basic authentication. Set `API_USERNAME` and `API_PASSWORD` in `.env` and restart the server.

```bash
curl -u admin:change-me http://127.0.0.1:8000/documents
curl -u admin:change-me -X POST http://127.0.0.1:8000/query \
     -H "Content-Type: application/json" -d '{"question": "What is this about?"}'
```

- In the `/docs` page, click **Authorize**, enter the username and password once, and **Try it out** sends them for you.
- The `/docs` page and the API schema (`/openapi.json`) load without a login; they contain no data from your documents. Calling any endpoint from them still requires the credentials.
- Wrong or missing credentials return `401`. If `API_USERNAME` or `API_PASSWORD` is not set, requests return `500` naming the missing setting; the API never runs unprotected.
- Basic auth sends the password with every request, encoded but not encrypted. On anything other than localhost, run the API behind HTTPS.
- Use an ASCII username and password.

---

## API reference

All paths in request bodies use the file's location **inside the docs folder**, e.g. `"folder/file.pdf"`. A full path also works if it is inside the docs folder. In JSON, use forward slashes (`C:/...`) or double backslashes (`C:\\...`); single backslashes break the JSON (422).

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ingest/initial` | Load every supported file; skip files already loaded |
| `GET` | `/documents` | List loaded files with chunk counts |
| `POST` | `/documents` | Add one file |
| `PUT` | `/documents` | Update one file |
| `DELETE` | `/documents?file_path=...` | Delete one file's chunks |
| `POST` | `/query` | Ask a question, get an answer with sources |

### `POST /ingest/initial`

Scans the docs folder (recursively), loads each supported file that is not yet in the database, and reports what happened. Files already loaded are skipped, so calling it twice adds nothing the second time.

Response `200`:
```json
{
  "total_files": 4,
  "ingested": [{"doc_id": "folder/a.pdf", "chunks": 12}],
  "skipped_already_loaded": ["b.docx"],
  "skipped_unsupported": ["notes.txt"],
  "failed": [{"doc_id": "scan.pdf", "reason": "No text found (empty or scanned file)"}]
}
```
`total_files` = ingested + skipped_already_loaded + skipped_unsupported + failed.
Errors: `400` if the docs folder does not exist.

### `POST /ingest/sync?force=false`

Makes the database match the docs folder in one call. This is how edits and deletions made directly in the folder reach the database.

| In the folder | In the database | Action |
|---|---|---|
| yes | no | **added** |
| yes | yes, content changed | **updated** (chunks and metadata replaced) |
| no | yes | **deleted** (chunks and metadata removed) |
| yes | yes, content identical | **unchanged** |

Changes are detected by a SHA-256 hash of the file (`content_hash` in the metadata), not by timestamps. A renamed or moved file appears as one `deleted` (old name) and one `added` (new name). Files ingested before hashes were stored are re-ingested once. `force=true` re-ingests every file, e.g. after changing `CHUNK_SIZE`.

Response `200`:
```json
{
  "added": ["new.pdf"],
  "updated": ["folder/a.pdf"],
  "deleted": ["old.pdf"],
  "unchanged": ["b.docx"],
  "failed": [{"doc_id": "scan.pdf", "reason": "No text found (empty or scanned file)"}]
}
```
One failing file is reported and does not stop the others. Errors: `400` if the docs folder does not exist.

### `GET /documents`

```json
{"folder/a.pdf": 12, "b.docx": 7}
```
Read-only. Use it to check the effect of every other call. Files that failed or are unsupported never appear here.

### `POST /documents` (add)

The file must already be in the docs folder.

Request:
```json
{"file_path": "folder/new.pdf"}
```
Response `201`:
```json
{"doc_id": "folder/new.pdf", "chunks": 9}
```

| Code | When |
|---|---|
| `201` | Added |
| `400` | Unsupported type, path outside the docs folder, or unreadable/empty/scanned file |
| `404` | File not found |
| `409` | Already in the database. Use `PUT` to replace it. |

### `PUT /documents` (update)

Replaces a file's chunks with its current content. The new version is read first; if that fails, the old chunks are kept. Chunks left over from a longer old version are removed.

Request:
```json
{"file_path": "folder/new.pdf"}
```
Response `200`:
```json
{"doc_id": "folder/new.pdf", "chunks_before": 9, "chunks_after": 6, "old_chunks_removed": 3}
```

| Code | When |
|---|---|
| `200` | Updated |
| `400` | Unsupported type, outside the docs folder, or unreadable new version (old chunks kept) |
| `404` | File not found, or not in the database yet. Use `POST` to add it. |

### `DELETE /documents?file_path=folder/new.pdf`

Removes every chunk of that file from the database. **The file itself is not deleted** from the docs folder.

Response `200`:
```json
{"doc_id": "folder/new.pdf", "chunks_deleted": 6, "file_still_in_folder": true}
```
If `file_still_in_folder` is `true`, the next initial load will add the file back.
Errors: `404` if the file is not in the database.

### `POST /query`

Request:
```json
{"question": "What does the leave policy say about carry-over?", "top_k": 5}
```
- `question`: required, not empty.
- `top_k`: optional, 1–20, default 5. How many reranked chunks are given to the LLM.

Response `200`:
```json
{
  "question": "What does the leave policy say about carry-over?",
  "answer": "Up to 10 days can be carried over [S1].",
  "sources": [
    {
      "source_id": "S1",
      "doc_id": "policies/leave.pdf",
      "file_name": "leave.pdf",
      "path": "/srv/rag/data/source/policies/leave.pdf",
      "page_number": 4,
      "page_source": "pdf",
      "reranker_score": 6.2153,
      "cited": true
    }
  ]
}
```
- `source_id` matches the `[S1]`, `[S2]` citations in the answer.
- `cited`: `true` if the answer actually refers to that source. Sources with `false` were retrieved but not used.
- `path`: the file's location on the machine running the API.
- `page_number`: the page the passage is on (the slide number for `.pptx`). `null` when there are no pages (`.txt`) or they cannot be determined (Word files).
- `page_source`: where the page number came from: `pdf`, `word_markers`, `libreoffice`, `slide` or `none`. See [Supported file types](#supported-file-types).
- `reranker_score`: higher means more relevant. It is a model score, not a probability.

| Code | When |
|---|---|
| `200` | Answered |
| `401` | Missing or wrong username/password |
| `400` | Question is only whitespace |
| `500` | LLM is misconfigured (unknown `LLM_PROVIDER`, missing API key). The message names the setting |
| `422` | Empty question, or `top_k` outside 1–20 |
| `502` | LLM call failed (network, quota, rejected key) |

### `POST /retrieve` (Retriever + reranker only)

Returns the best chunks for a question. **No LLM is called.** Use it to test retrieval on its own.

Request:
```json
{"question": "What is the leave carry-over policy?", "top_k": 5, "candidate_top_k": 20}
```
- `question`: required, not empty.
- `top_k`: optional, 1–20, default 5. How many reranked chunks to return.
- `candidate_top_k`: optional, 1–100, default `RERANK_CANDIDATES`. How many chunks vector search hands to the reranker. Must be at least `top_k`.

Response `200`:
```json
{
  "question": "What is the leave carry-over policy?",
  "top_k": 5,
  "chunks": [
    {
      "source_id": "S1",
      "text": "Employees may carry over up to 10 unused leave days...",
      "doc_id": "policies/leave.pdf",
      "file_name": "leave.pdf",
      "path": "/srv/rag/data/source/policies/leave.pdf",
      "page_number": 4,
      "page_source": "pdf",
      "chunk_id": 7,
      "retrieval_rank": 3,
      "cosine_similarity": 0.7123,
      "rerank_rank": 1,
      "reranker_score": 8.2130
    }
  ]
}
```
- Chunks are in final order, best first. `retrieval_rank` is the position before reranking, `rerank_rank` after.
- `reranker_score` is a model score (higher is more relevant), not a probability.
- Fields that don't apply are `null` (for example `page_number` for `.txt`).

| Code | When |
|---|---|
| `200` | Chunks returned (the list is empty if nothing is stored) |
| `400` | `candidate_top_k` is smaller than `top_k`, or the vector store is misconfigured |
| `401` | Missing or wrong login |
| `422` | Empty question, or a number out of range |

### `POST /generate` (Generator only)

Answers a question from the chunks **you supply**. **No retrieval is done**, so the answer depends only on the question, the chunks and the LLM. Use it to test generation on its own.

Request:
```json
{
  "question": "What is the leave carry-over policy?",
  "chunks": [
    {"text": "Employees may carry over up to 10 unused leave days.",
     "doc_id": "policies/leave.pdf", "page_number": 4}
  ]
}
```
- `chunks[].text` is required. `doc_id`, `file_name`, `path`, `page_number`, `page_source` and `reranker_score` are optional.
- The chunk fields use the same names as in the `/retrieve` response, so you can post the `chunks` array from `/retrieve` as it is. Extra fields are ignored.
- An empty `chunks` list is allowed. The answer is then a fixed "could not find relevant documents" message and the LLM is not called.

Response `200` (same shape as `/query`):
```json
{
  "question": "What is the leave carry-over policy?",
  "answer": "Up to 10 days can be carried over [S1].",
  "sources": [
    {"source_id": "S1", "doc_id": "policies/leave.pdf", "file_name": null, "path": null,
     "page_number": 4, "page_source": null, "reranker_score": 0.0, "cited": true}
  ]
}
```
`S1`, `S2`, … follow the order of the chunks you sent. `cited` is `true` for sources the answer refers to.

| Code | When |
|---|---|
| `200` | Answer generated |
| `401` | Missing or wrong login |
| `422` | Empty question, or a chunk without `text` |
| `500` | LLM misconfigured (unknown `LLM_PROVIDER`, missing API key) |
| `502` | LLM call failed (network, quota, rejected key) |

`POST /query` does both steps in one call.

#### Testing with Promptfoo (or any external test tool)

Both endpoints need the Basic login. Send it as an `Authorization` header with the base64 of `username:password`:
```bash
echo -n 'abc:xyz' | base64        # YWJjOnh5eg==
```
Example `promptfooconfig.yaml` for the retriever (an untested sketch; adjust to your Promptfoo version):
```yaml
providers:
  - id: http://127.0.0.1:8000/retrieve
    config:
      method: POST
      headers:
        Content-Type: application/json
        Authorization: "Basic YWJjOnh5eg=="
      body:
        question: "{{question}}"
        top_k: 5
      transformResponse: json
tests:
  - vars:
      question: "How many leave days can be carried over?"
      expected_doc: "policies/leave.pdf"
    assert:
      - type: javascript
        value: "output.chunks[0].doc_id === context.vars.expected_doc"
```
For the generator, post `{"question": "{{question}}", "chunks": [...golden context...]}` to `/generate` and use `transformResponse: json.answer` so a rubric (`llm-rubric`) grades the answer text. Keep `LLM_TEMPERATURE=0` for repeatable results.

Ask about **content written in the documents**. File names and document numbers are not part of the searchable text.

---

## Typical workflow

1. Put documents in `data/source/`.
2. Start the API: `python -m uvicorn app:app`.
3. `POST /ingest/initial` once. Check `GET /documents`. After that, `POST /ingest/sync` whenever files change.
4. Later changes, one file at a time:
   - new file copied into the folder → `POST /documents`
   - file edited → `PUT /documents`
   - file removed → `DELETE /documents?file_path=...`
5. Ask questions with `POST /query`.

---

## Command-line Q&A (main.py)

```bash
# macOS / Linux
source .venv/bin/activate
python main.py
```
```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
python main.py
```
Starts an interactive question loop in the terminal and prints each answer with its source citations. It uses the LLM set in `.env`. It **does not load documents**; run `POST /ingest/initial` first (see [Run the API](#run-the-api)). Type `exit` to stop.

The same pipeline is available over HTTP with `curl`:

```bash
curl -u USER:PASS -X POST localhost:8000/ingest/initial
curl -u USER:PASS -H 'content-type: application/json' \
  -d '{"question":"How many days of annual leave do employees get?"}' localhost:8000/query
```

---

## Data and security

- `data/` is in `.gitignore`: documents, the database and any local state are **never committed**. Verify before every push:
  ```bash
  git ls-files data .env      # must print nothing
  ```
- `.env` holds the LLM API key or AWS credentials and is git-ignored. Do not paste keys into code or commits.
- Do not put client or company names, or real document names, in code, commit messages or PR descriptions.
- Asking a question sends the retrieved chunk text to the configured LLM provider. Loading, chunking and embedding stay on your machine.

### Upgrading from an older version

Databases built before `doc_id` was introduced have chunks without it. They cannot be updated or deleted per file, and loading again would duplicate them. Delete `data/chroma_db` once and run `POST /ingest/initial`.

---

## Known limitations

| Limitation | Effect |
|---|---|
| Scanned / image-only PDFs | No OCR yet. Reported as `failed: No text found`. |
| `.xlsx`, `.ppt`, `.htm`, `.rtf` | Not supported. Listed under `skipped_unsupported`. |
| Legacy `.doc` | Needs LibreOffice. Without it the file is reported under `failed` with a message saying so. |
| `.pptx` content | Text on slides and speaker notes only. Text inside images, charts and SmartArt is not read. |
| `.txt` | No page numbers. Encoding: UTF-8 or UTF-16 (with BOM), otherwise Windows-1252. |
| Initial load is synchronous | The request runs until every file is embedded. Fine for a POC; large corpora (GBs) need a background job or scheduler with a status endpoint. |
| Initial load does not detect edits or deletions | Use `PUT` / `DELETE` for changed or removed files. |
| No relevance cutoff | `/query` always returns `top_k` sources, even when the answer is "not enough information". Treat `sources` as *retrieved*, not necessarily *used*. |
| Same content in two formats | A document stored as both `.pdf` and `.docx` can return the same passage twice. |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `uvicorn` / `uv` is not recognized | Use `python -m uvicorn ...` / `python -m uv ...` |
| `Activate.ps1` cannot be loaded | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `ModuleNotFoundError` | The venv is not active, or packages were installed elsewhere. Activate `.venv` and reinstall from `requirements.txt`. |
| `422 JSON decode error` in `/docs` | Backslashes in a path. Use `/` or `\\`. |
| `401 Unauthorized` | Missing or wrong `API_USERNAME` / `API_PASSWORD`. Use `curl -u user:pass`, or **Authorize** in `/docs` |
| `API authentication is not configured` | Set `API_USERNAME` and `API_PASSWORD` in `.env` and restart the server |
| `404 Not Found` at `http://127.0.0.1:8000/` | Expected. Open `/docs`. |
| `405 Method Not Allowed` | Endpoint opened in the browser address bar (sends GET). Use `/docs`. |
| Port 8000 already in use | Stop the other server (Ctrl+C), or add `--port 8001` |
| Cannot delete `data/chroma_db` on Windows ("used by another process") | Stop the server and `main.py`, then `Get-Process python* \| Stop-Process -Force` and delete again |
| `XAI_API_KEY is not set` (or `GOOGLE_API_KEY`) | Add the key for your `LLM_PROVIDER` to `.env` in the project root and restart the server |
| `AWS_REGION is not set` | Set `AWS_REGION` in `.env` when `LLM_PROVIDER=bedrock` |
| `Unknown LLM_PROVIDER 'bedrock:...'` | `LLM_PROVIDER` takes only the name. Use `LLM_PROVIDER=bedrock` and `LLM_MODEL=us.amazon.nova-pro-v1:0` |
| Bedrock `AccessDeniedException` / `ValidationException` | Enable model access in the Bedrock console for that region, and use a model ID or inference profile available there |
| `/query` is slow or times out, error names a different model than `.env` | Restart the server so it reloads `.env`. A server started before the change keeps the old provider |
| `Unknown LLM_PROVIDER` | Use one of the providers listed in the error message |
| "unauthenticated requests to the HF Hub" warning | Harmless. Optionally set `HF_TOKEN` for faster model downloads. |
| ChromaDB distance-metric error | The collection was created with a different metric. Back up and delete `data/chroma_db`, then run the initial load. |

---

## License

MIT
