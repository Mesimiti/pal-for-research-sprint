# PAL for Research v2 — Progress Log

## Status Summary
- **GCP Project:** `gemini-sprints26hyd-1270` | **Region:** `asia-south1` (Education track, \$5/month budget cap)
- **Current Phase:** v2 reconciliation complete and verified inside local `.venv/` (`google-genai==3.12.0`). Live `--live-url` verification pending `GEMINI_API_KEY` in shell or Cloud Run env.

## Checklist
- [x] Audit existing workspace files against v2 specification and live `v1beta` docs
- [x] Update `plan.md`, `implement.md`, and `progress.md`
- [x] Add `.gitignore` (excluding `.env` and `.venv/`) and update `requirements.txt`, `.env.example`, `models.py`
- [x] Refactor `gemini_client.py` to official `google-genai` SDK (`client.interactions.create` + `client.decisions.create`, `v1beta`, `GEMINI_API_KEY` only, `store=False`, `NEON_THINKING_LEVEL` default `low`)
- [x] Patch `app.py` (`true_description`/`false_description` criteria, EN everyday Indian analogies, `asia-south1` + SDK health metadata) and `static/index.html`
- [x] Update `smoke_test.py` for `google-genai` client-factory interface + `noul` criteria schema + Stage 3 scoping checks
- [x] Create local `.venv/`, install `requirements.txt`, run `py_compile` + `smoke_test.py`, and record results

## Verification Log
- `.venv` created with Python 3.11.4 and installed `google-genai==3.12.0`, `fastapi==0.169.1`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `httpx==0.29.0`.
- SDK initialization check (`_default_client_factory('dummy-key-for-init-check', 60.0)`) — **exit 0**:
  - `google-genai: 3.12.0`
  - Confirmed `client.interactions.create` and `client.decisions.create` exist on `v1beta` client.
- `.venv\Scripts\python.exe -m py_compile models.py gemini_client.py grounding.py app.py smoke_test.py` — **exit 0**.
- `.venv\Scripts\python.exe smoke_test.py` — **ALL HERMETIC SMOKE TESTS PASSED**:
  - `0.` Health metadata (`asia-south1`, `google-genai`, `thinking_level=low`) + SPA (`"Why did PAL decide this?"` drawer)
  - `1a.` Blocked `unchecked_prereqs` -> `input-required` (0 SDK calls)
  - `1b.` Low confidence (`< 0.70`) -> `input-required` (0 SDK calls)
  - `1c.` Low value (`< 0.60`) -> `input-required` (0 SDK calls)
  - `2a.` Unlocked Socratic refusal check (1 question, no answer dump, grounded citations)
  - `3a.` Stage 1 server-side grounding flags unstated/null limitations
  - `3b.` Stage 2 prereqs + `true_description`/`false_description` `noul` criteria + 6 XAI telemetry items
  - `3c.` Stage 3 Hinglish scoping filters already-checked card -> `degraded` flag
  - `2b.` Guardrail catches answer dump + ungrounded citations (`[14]`, `et al.`) -> `degraded`
  - `4a.` Upstream HTTP `429` quota surfaced honestly as `degraded`
  - `4b.` Missing `GEMINI_API_KEY` -> HTTP `503` `degraded`
- **Deferred (by design):** Live Gemini endpoint test (`python smoke_test.py --live-url <url>`) pending `GEMINI_API_KEY` in shell or Cloud Run environment.
