# RAG Compliance Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the five highest-priority gaps found in the requirements review: pluggable LLMs with Grok as default, chunk sizes that fit the models, source-folder sync, linkable citations, and DOCX page numbers.

**Architecture:** Each phase is independent and ships on its own. The LLM phase introduces a small provider registry (`generation/llm/`) that `generator.py` depends on instead of a concrete SDK class, so new providers are added by dropping in a module (Open/Closed). The other phases extend the existing ingestion / retrieval / API modules in place.

**Tech Stack:** Python 3.12, FastAPI, LangChain (`langchain-core`, `langchain-xai`, `langchain-google-genai`), ChromaDB, sentence-transformers, pytest.

**Spec:** Requirements 1–7 in the original request, plus the gap table produced in the review (LLM #1–4, Chunking #2, Ingestion #1–3, Retriever #1–3, Embeddings #2).

## Global Constraints

- Every setting comes from environment / `.env`; nothing provider- or model-specific is hardcoded in pipeline code.
- `LLM_PROVIDER` defaults to `grok`.
- Grok uses `langchain-xai` (`ChatXAI`) and reads its key from `XAI_API_KEY`.
- Gemini keeps working via `LLM_PROVIDER=gemini` and `GOOGLE_API_KEY`.
- Adding a provider must not require editing `generator.py`, `factory.py` or `registry.py`.
- Tests run offline: no network calls, no model downloads (use fakes / monkeypatching).
- Test command: `.venv/bin/python -m pytest -q`.
- Every new `.env` key is added to `.env.example` and the README in the same task that introduces it.

## Review Focus

- `LLM_PROVIDER` set to an unknown name (e.g. `grk`) → clear error naming the valid providers, not a `KeyError`. Pinned in Task 1.
- `LLM_PROVIDER` set with odd case/whitespace (`" Grok "`) → treated as `grok`. Pinned in Task 2.
- Selected provider's API key missing → `/query` returns HTTP 500 with a message naming the env var, not 502. Pinned in Task 3.
- `LLM_MODEL` blank or unset → provider's default model is used. Pinned in Task 2.
- A file renamed inside `SOURCE_DIR` → old doc_id removed, new doc_id added on sync. Pinned in Task 6.

---

## Phase 1 — LLM (Open/Closed, Grok default)

### File structure

| File | Responsibility |
|---|---|
| `generation/llm/__init__.py` | Public API: `create_llm`, `load_llm_settings`, `LLMSettings`, `LLMConfigError`, `available_providers`; imports `providers` so built-ins self-register |
| `generation/llm/base.py` | `LLMSettings` dataclass, `LLMProvider` abstract base, `LLMConfigError` |
| `generation/llm/registry.py` | `register_provider` decorator, `get_provider`, `available_providers` |
| `generation/llm/factory.py` | `load_llm_settings(env)`, `create_llm(settings)` |
| `generation/llm/providers/__init__.py` | Imports each built-in provider module |
| `generation/llm/providers/grok.py` | `GrokProvider` → `ChatXAI` |
| `generation/llm/providers/gemini.py` | `GeminiProvider` → `ChatGoogleGenerativeAI` |
| `tests/llm/…` | Tests for the above |

### Task 1: Provider contract and registry

**Files:**
- Create: `generation/llm/base.py`, `generation/llm/registry.py`
- Create: `requirements-dev.txt` (`pytest`), `tests/__init__.py`, `tests/llm/__init__.py`, `pytest.ini` (`testpaths = tests`)
- Test: `tests/llm/test_registry.py`

**Interfaces:**
- Produces:
  - `LLMConfigError(ValueError)`
  - `@dataclass(frozen=True) LLMSettings(provider: str, model: str | None, temperature: float, extra: dict[str, str] = {})` (use `field(default_factory=dict)`)
  - `class LLMProvider(ABC)`: class attrs `name: str`, `default_model: str`, `api_key_env: str`; abstract `build(self, settings: LLMSettings, api_key: str) -> BaseChatModel`
  - `register_provider(cls: type[LLMProvider]) -> type[LLMProvider]` (decorator; keyed by `cls.name.lower()`; raises `ValueError` on duplicate name)
  - `get_provider(name: str) -> LLMProvider` (instance; raises `LLMConfigError` listing valid names when unknown)
  - `available_providers() -> list[str]` (sorted)

- [ ] **Step 1: Write failing tests** in `tests/llm/test_registry.py`. Use a fixture that snapshots and restores the registry dict so test providers don't leak.
  - `test_registered_provider_is_returned`: register a `FakeProvider(name="fake")`; `get_provider("fake")` is a `FakeProvider` instance; `"fake" in available_providers()`.
  - `test_unknown_provider_lists_valid_names`: `pytest.raises(LLMConfigError, match="fake")` for `get_provider("nope")`.
  - `test_duplicate_name_rejected`: registering a second class with `name="fake"` raises `ValueError`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/llm/test_registry.py -q` → FAIL (ImportError).
- [ ] **Step 3: Implement** `base.py` and `registry.py` per Interfaces. Registry is a module-level `dict[str, type[LLMProvider]]`.
- [ ] **Step 4: Run** same command → 3 passed.
- [ ] **Step 5: Commit** `feat(llm): add provider contract and registry`.

### Task 2: Grok + Gemini providers and the factory

**Files:**
- Create: `generation/llm/providers/__init__.py`, `providers/grok.py`, `providers/gemini.py`, `generation/llm/factory.py`, `generation/llm/__init__.py`
- Modify: `requirements.txt` (add `langchain-xai`), `.env.example`
- Test: `tests/llm/test_factory.py`, `tests/llm/test_providers.py`

**Interfaces:**
- Consumes: Task 1 names.
- Produces:
  - `load_llm_settings(env: Mapping[str, str] | None = None) -> LLMSettings` — reads `LLM_PROVIDER` (default `"grok"`, `.strip().lower()`), `LLM_MODEL` (blank → `None`), `LLM_TEMPERATURE` (default `0`; non-numeric → `LLMConfigError`). `env=None` means `os.environ`.
  - `create_llm(settings: LLMSettings | None = None, env: Mapping[str, str] | None = None) -> BaseChatModel` — resolves provider, reads `env[provider.api_key_env]` (missing/blank → `LLMConfigError` whose message names the env var), fills `model` with `provider.default_model` when `None`, calls `provider.build`.
  - `GrokProvider`: `name="grok"`, `api_key_env="XAI_API_KEY"`, `default_model` = the `ChatXAI` default model at install time (check `ChatXAI.model_fields["model_name"].default`), builds `ChatXAI(model=…, temperature=…, xai_api_key=…)`.
  - `GeminiProvider`: `name="gemini"`, `api_key_env="GOOGLE_API_KEY"`, `default_model="gemini-2.5-flash"`, builds `ChatGoogleGenerativeAI(model=…, temperature=…, google_api_key=…)`.
  - Provider SDK imports happen inside `build()` so an uninstalled SDK only fails when that provider is selected.

- [ ] **Step 1: Write failing tests.**
  - `test_factory.py`
    - `test_defaults_to_grok`: `load_llm_settings({}).provider == "grok"`, `.model is None`, `.temperature == 0.0`.
    - `test_provider_name_normalised`: `load_llm_settings({"LLM_PROVIDER": " Grok "}).provider == "grok"`.
    - `test_blank_model_means_default`: `{"LLM_MODEL": "  "}` → `model is None`.
    - `test_bad_temperature`: `{"LLM_TEMPERATURE": "hot"}` → `LLMConfigError`.
    - `test_missing_key_names_env_var`: `create_llm(LLMSettings("grok", None, 0), env={})` raises `LLMConfigError` matching `"XAI_API_KEY"`.
    - `test_new_provider_needs_no_factory_change`: register a fake provider returning `FakeListChatModel(responses=["hi"])`; `create_llm(LLMSettings("fake", None, 0), env={"FAKE_KEY": "k"}).invoke("x").content == "hi"`, and the fake's `build` received `settings.model == FakeProvider.default_model`.
  - `test_providers.py`
    - `test_grok_builds_chatxai`: `create_llm(LLMSettings("grok", "grok-test", 0.2), env={"XAI_API_KEY": "k"})` is a `ChatXAI` with `model_name == "grok-test"` and `temperature == 0.2`.
    - `test_gemini_builds_chat_google`: same pattern → `ChatGoogleGenerativeAI`, `model` ends with `"gemini-test"`.
    - `test_builtins_registered`: `{"grok", "gemini"} <= set(available_providers())`.
- [ ] **Step 2: Install & run** `uv pip install --python .venv langchain-xai pytest` then `.venv/bin/python -m pytest tests/llm -q` → new tests FAIL.
- [ ] **Step 3: Implement** providers, factory and package `__init__` per Interfaces. Update `.env.example`: replace the Gemini block with
  ```
  # LLM (generation). Providers: grok (default), gemini
  LLM_PROVIDER=grok
  LLM_MODEL=
  LLM_TEMPERATURE=0
  XAI_API_KEY=xxxxxx
  # GOOGLE_API_KEY=xxxxxx   # only when LLM_PROVIDER=gemini
  ```
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/llm -q` → all pass.
- [ ] **Step 5: Commit** `feat(llm): add Grok (default) and Gemini providers with env-driven factory`.

### Task 3: Wire the generator and API to the factory

**Files:**
- Modify: `generation/generator.py` (remove Gemini imports/env reads; `get_llm` delegates to `create_llm`), `generation/__init__.py`, `app.py:119-122`, `main.py` (Gemini wording), `README.md` (LLM config section, "Adding a provider" section)
- Test: `tests/test_generator.py`, `tests/test_api_query.py`

**Interfaces:**
- Consumes: `create_llm`, `LLMConfigError`.
- Produces:
  - `get_llm() -> BaseChatModel` (cached after first call; cache reset helper `reset_llm_cache() -> None` for tests)
  - `generate_answer(query: str, documents: list[Document], llm: BaseChatModel | None = None) -> str` — `llm=None` uses `get_llm()`.
  - `/query`: `LLMConfigError` → HTTP 500 `detail` containing the message; other exceptions still → 502.

- [ ] **Step 1: Write failing tests.**
  - `test_generate_answer_uses_injected_llm`: `FakeListChatModel(responses=["Answer [S1]"])`, one `Document("text", metadata={"source": "a.pdf", "page_number": 2})` → returns `"Answer [S1]"`.
  - `test_generator_has_no_provider_imports`: `"langchain_google_genai" not in Path("generation/generator.py").read_text()` and same for `"langchain_xai"`.
  - `test_query_missing_key_returns_500` (FastAPI `TestClient`, monkeypatch `app.retrieve_documents` to return one Document and `generation.generator.create_llm` to raise `LLMConfigError("XAI_API_KEY is not set")`, call `reset_llm_cache()`): status 500, `"XAI_API_KEY" in detail`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest -q` → new tests FAIL.
- [ ] **Step 3: Implement** per Interfaces. Docstrings/prints say "LLM" not "Gemini".
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q` → all pass. Smoke: `.venv/bin/python -c "import app"` succeeds.
- [ ] **Step 5: Commit** `refactor(generation): depend on LLM factory; map config errors to 500`.

---

## Phase 2 — Chunk size vs. model limits

### Task 4: Validate chunk size against embedding/reranker limits and fix embedding config

**Files:**
- Modify: `ingestion/text_chunker.py`, `ingestion/vector_store.py:60-76`, `.env.example` (`CHUNK_SIZE=250`, `CHUNK_OVERLAP=50`, add `EMBEDDING_DEVICE=cpu`, `RERANK_CANDIDATES=20`), README
- Delete: `ingestion/embedding.py` (duplicate; `vector_store.get_embedding_function` becomes the single source and honours `EMBEDDING_DEVICE`)
- Test: `tests/test_chunk_limits.py`

**Interfaces:**
- Produces: `validate_chunk_size(chunk_size: int, model_max_tokens: int) -> None` in `text_chunker.py` — raises `ValueError` mentioning both numbers when `chunk_size > model_max_tokens`. Called from `vector_store.get_vector_store()` with `embeddings._client.max_seq_length` (sentence-transformers) — skip the check if the attribute is absent.

- [ ] **Step 1: Tests**: `validate_chunk_size(250, 256)` passes; `validate_chunk_size(1000, 256)` raises matching `"1000"` and `"256"`; `get_embedding_function()` passes `EMBEDDING_DEVICE` from env (monkeypatch `HuggingFaceEmbeddings` to capture kwargs).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `fix(chunking): keep chunks within embedding model limit; honour EMBEDDING_DEVICE`.

Note for README: existing collections built with 1000-token chunks must be re-ingested (delete `CHROMA_DIR` or run the Phase 3 sync with `force=True`).

---

## Phase 3 — Source sync (updates and deletes reach the DB)

### Task 5: Record a content hash per file

**Files:** Modify `ingestion/document_loader.py:95-121`. Test `tests/test_metadata.py`.

**Interfaces:** Produces metadata key `content_hash` (sha256 hex of file bytes) on every Document from `get_file_metadata`, plus `file_content_hash(path: Path) -> str`.

- [ ] Tests: two files with same bytes → same hash; edited file → different hash; `load_file(pdf)` docs carry `content_hash`. Run → FAIL → implement → PASS → commit `feat(ingestion): store content hash in metadata`.

### Task 6: `sync_source()` and `POST /ingest/sync`

**Files:** Create `ingestion/sync.py`. Modify `ingestion/vector_store.py` (add `get_ingested_hashes() -> dict[str, str]` — doc_id → content_hash, from metadatas), `app.py` (new endpoint; `/ingest/initial` stays as-is). Test `tests/test_sync.py`.

**Interfaces:**
- Consumes: `list_source_files`, `to_doc_id`, `file_content_hash`, `add_document`, `update_document`, `delete_document`.
- Produces: `sync_source(force: bool = False) -> dict` with keys `added`, `updated`, `deleted`, `unchanged`, `failed` (lists of doc_ids; `failed` items `{doc_id, reason}`). Rules: on disk & not in DB → add; in both & hash differs (or stored hash missing, or `force`) → update; in DB & not on disk → delete; unsupported extensions ignored.

- [ ] Tests (tmp `SOURCE_DIR` + in-memory Chroma via monkeypatched `get_vector_store`, fake embeddings `langchain_core.embeddings.FakeEmbeddings(size=8)`): new file → `added`; edited file → `updated` and chunk text replaced; removed file → `deleted` and zero chunks remain for its doc_id; **renamed file → old in `deleted`, new in `added`**; second run with no changes → all in `unchanged`; one corrupt PDF → in `failed`, others still processed.
- [ ] Run → FAIL → implement → PASS → README section → commit `feat(ingestion): sync source folder to vector DB`.

---

## Phase 4 — Citations with file path and page links

### Task 7: Citation objects and file-serving endpoint

**Files:** Create `retrieval/citations.py`. Modify `app.py` (use it in `/query`; add `GET /files/{doc_id:path}`), `generation/generator.py` (`prepare_context` uses `doc_id`, not absolute `source`), README. Test `tests/test_citations.py`.

**Interfaces:**
- Produces: `build_citation(source_id: str, metadata: dict, base_url: str) -> dict` returning `{source_id, doc_id, file_name, page_number, path, url, reranker_score}` where `url = f"{base_url}/files/{quote(doc_id)}"` plus `#page={n}` when `file_type == "pdf"` and page is known. `path` is the absolute `source`. `base_url` comes from `PUBLIC_BASE_URL` env, falling back to `request.base_url`.
- `/files/{doc_id:path}`: resolves inside `SOURCE_DIR` with the same guard as `document_ops._resolve`; 404 if missing; returns `FileResponse` with `content_disposition_type="inline"`.

- [ ] Tests: PDF citation URL ends `/files/hr/leave.pdf#page=3`; DOCX citation has no `#page`; doc_id with spaces is URL-quoted; `GET /files/../../etc/passwd` → 400/404, never 200; `GET /files/<existing pdf>` → 200 `application/pdf`; `/query` response sources include `file_name`, `path`, `url`; context passed to LLM contains no absolute path.
- [ ] Run → FAIL → implement → PASS → commit `feat(api): return linkable citations and serve source files`.

---

## Phase 5 — DOCX page numbers

### Task 8: DOCX → PDF conversion for page-accurate chunks

**Files:** Modify `ingestion/document_loader.py` (`load_docx`), `.env.example` (`DOCX_PAGE_MODE=libreoffice` | `none`), README. Test `tests/test_docx_pages.py`.

**Interfaces:**
- Produces: `convert_to_pdf(path: Path, out_dir: Path) -> Path` (reuses `get_libreoffice_executable`, headless `--convert-to pdf`). `load_docx` in `libreoffice` mode converts, runs `load_pdf` on the result, then overwrites file-level metadata with the original DOCX's (`source`, `doc_id`, `file_name`, `file_type="docx"`, `content_hash`) while keeping `page_number`. If LibreOffice is unavailable, log a warning and fall back to today's single-document behaviour (no `page_number`).

- [ ] Tests (monkeypatch `convert_to_pdf` to return a fixture 2-page PDF): chunks carry `page_number` 1 and 2 and `doc_id`/`file_type` of the DOCX; `DOCX_PAGE_MODE=none` → no `page_number`; converter raising `FileNotFoundError` → fallback, no exception.
- [ ] Run → FAIL → implement → PASS → commit `feat(ingestion): page numbers for DOCX via PDF conversion`.

Citation links for DOCX stay without `#page` (browsers can't jump to a page in DOCX); the page number is still shown in `sources`.
