# PAL for Research v2 — Implementation Blueprint

## File Layout
```
pal-for-research-sprint/
├── plan.md                 # Architecture, pillars, failure-mode contract
├── implement.md            # Implementation blueprint & module responsibilities
├── progress.md             # Live execution & verification checklist
├── app.py                  # FastAPI server, routes, Python gates, static SPA serving
├── models.py               # Pydantic v2 request/response schemas & thresholds
├── gemini_client.py        # google-genai v1beta wrapper (interactions + decisions)
├── grounding.py            # Server-side anchor verification, citation & Socratic guardrails
├── static/
│   └── index.html          # Zero-build single-page HTML/CSS/JS app with XAI drawer
├── smoke_test.py           # Verification suite (blocked gate + unlocked Socratic refusal)
├── requirements.txt        # Minimal Cloud Run Python dependencies (incl. google-genai>=3.8.0)
├── Dockerfile              # Cloud Run container binding to 0.0.0.0:$PORT
├── .dockerignore           # Exclude local artifacts/venvs/env files
├── .gitignore              # Exclude .env, .venv/, caches, IDE artifacts
└── .env.example            # Environment variable template (no real secrets)
```

## Module Details

### 1. `models.py`
- Constants:
  - `GCP_PROJECT_ID = "gemini-sprints26hyd-1270"`
  - `GCP_REGION = "asia-south1"`
  - `MONTHLY_BUDGET_USD = 5`
  - `REASONING_MODEL = "gemini-4-neon"`
  - `DECISION_MODEL = "gemini-decision-2"`
  - `DEFAULT_THINKING_LEVEL = "low"` (configurable via `NEON_THINKING_LEVEL` in `low | medium | high | xhigh`)
  - `MIN_CONFIDENCE_THRESHOLD = 0.70`
  - `MIN_VALUE_THRESHOLD = 0.60`
  - `SUPPORTED_LANGUAGES = ("en", "hi", "hinglish")`
- Common status envelope:
  - `status: Literal["ok", "input-required", "degraded"]`
  - `error: ApiErrorDetail | None` (`code`, `http_status`, `upstream_status`, `message`, `retryable`)
  - `xai: XaiTelemetry | None` (rendered in collapsible "Why did PAL decide this?" drawer)
- Stage models: `DecodeRequest/Response`, `PrereqsRequest/Response`, `ScaffoldRequest/Response`, `CoachRequest/Response`, `HealthResponse`.

### 2. `gemini_client.py`
- Uses the official `google-genai` SDK (`from google import genai` / `from google.genai import errors as genai_errors`).
- Reads `GEMINI_API_KEY` strictly from `os.environ` per call (no `GOOGLE_API_KEY` fallback, no Vertex AI wrapper); missing key immediately raises `GeminiApiError(http_status=503, code="MISSING_API_KEY", ...)`.
- Reads `NEON_THINKING_LEVEL` from `os.environ`, defaulting to `"low"` (validated against `{"low", "medium", "high", "xhigh"}`).
- Constructs `genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 60_000})` and executes sync SDK calls via `asyncio.to_thread(...)`.
- Accepts optional `client_factory` parameter for hermetic testing in `smoke_test.py` without touching real endpoints or mocking app business logic.
- `generate_json(...)`: calls `client.interactions.create(model="gemini-4-neon", input=..., system_instruction=..., response_format={"type":"text","mime_type":"application/json","schema":...}, generation_config={"thinking_level": ...}, store=False)`. Extracts text from `interaction.output_text` with fallback traversal of `steps`.
- `decide(...)`: calls `client.decisions.create(model="gemini-decision-2", input=..., questions=...)`. Normalizes SDK Pydantic/object or dict answers strictly—if a required calibrated field (`noul`/`choice`/`score`, `confidence`) is absent, raises `INVALID_DECISION_RESPONSE` instead of fabricating defaults.
- Maps `google.genai.errors.APIError` / HTTP status codes honestly:
  - `429` or `RESOURCE_EXHAUSTED` / `QUOTA` -> `QUOTA_EXCEEDED` (`http_status=429`, `retryable=True`)
  - `401` / `403` -> `AUTH_ERROR`
  - `404` -> `MODEL_NOT_FOUND`
  - Timeouts -> `UPSTREAM_TIMEOUT` (`504`)
  - Other `4xx`/`5xx` or connection errors -> `UPSTREAM_HTTP_ERROR` / `NETWORK_ERROR` (`502`)

### 3. `grounding.py`
- `normalize_for_match(text)`: collapses whitespace, unifies curly quotes/dashes, lowercases for robust verbatim matching.
- `verify_claim_grounding(claim, source_text)`: returns `grounding_status` (`verified`, `unverified`, `unstated`), `verified`, `note`.
- `verify_decode_grounding(...)`: checks `problem`, `core_idea`, `method`, and every `limitations[]` item; explicitly flags `limitations_flagged=True` if limitations list is empty or contains `unstated`/`unverified` items.
- `count_questions(text)`: counts distinct `?` characters.
- `find_ungrounded_citations(texts, source_text)`: flags bracketed numeric citations (`[1]`, `[12]`), `Author et al.`, `(Author, 2023)`, and quoted spans not present in `source_text`.
- `detect_answer_dump(texts)`: catches explicit final-answer phrasing in EN, Hindi, and Hinglish.

### 4. `app.py`
- Stateless FastAPI app serving `static/index.html` at `/`.
- `GET /api/health` — honest key presence, region (`asia-south1`), SDK (`google-genai`), active `thinking_level`, model names, thresholds.
- `POST /api/decode` — Stage 1 with grounding check.
- `POST /api/prereqs` — Stage 2 with 3–5 ordered prereqs + `gemini-decision-2` batch calibration using `noul` criteria keys **`true_description`** and **`false_description`** (matching `v1beta` `Schema: Criteria`).
- `POST /api/scaffold` — Stage 3 scoped strictly to unchecked prereqs using everyday Indian analogies in EN/HI/Hinglish + `gemini-decision-2` scaffold-depth telemetry.
- `POST /api/coach` — Stage 4 with **Python gate first**:
  1. Empty/short `source_text` -> `input-required`
  2. Non-empty `unchecked_prereqs` -> `input-required` (`UNCHECKED_PREREQS`)
  3. Empty `prerequisites` or missing calibration fields -> `input-required` (`MISSING_CALIBRATION`)
  4. Any prerequisite `dependency_confidence < 0.70` -> `input-required` (`LOW_CONFIDENCE`)
  5. Any prerequisite `dependency_value < 0.60` -> `input-required` (`LOW_VALUE`)
  6. Only after all checks pass: `gemini-decision-2` step selection (also gated at `confidence >= 0.70`) -> `gemini-4-neon` returning strictly 1 Socratic guiding question + rubric + verified `focus_anchor`.

### 5. `static/index.html`
- Zero-build responsive single-page HTML/CSS/JS app (Devanagari font fallback included).
- Header displays `gemini-sprints26hyd-1270 · asia-south1`, language switcher (`English`, `हिन्दी`, `Hinglish`), and live health badge.
- Collapsible `<details>` **"Why did PAL decide this?"** XAI drawer inside Stages 2, 3, and 4 displaying calibrated `value`, `confidence`, probability bars, thresholds, and gating rationale.
- Explicit error/degraded alert banners showing exact HTTP status, error code, and message.

### 6. Deployment & Verification
- `Dockerfile`: `python:3.11-slim`, non-root user, `CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080}"]`.
- `requirements.txt`: `fastapi`, `uvicorn[standard]`, `pydantic`, `google-genai>=3.8.0`, `httpx`.
- `.env.example`: `GEMINI_API_KEY=`, `PORT=8080`, `GCP_PROJECT_ID=gemini-sprints26hyd-1270`, `GCP_REGION=asia-south1`, `NEON_THINKING_LEVEL=low`.
- `.gitignore`: excludes `.env`, `.env.*` (keeping `.env.example`), `.venv/`, `venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`.
- `smoke_test.py`: executable standalone (`python smoke_test.py`) using a fake `google-genai` client factory for hermetic tests, AND `python smoke_test.py --live-url http://localhost:8080` for live end-to-end verification once `GEMINI_API_KEY` is configured.
