# PAL for Research v2 — Architecture & Plan

## Context
- **Track:** Education (Google Cloud Run sprint)
- **GCP Project:** `gemini-sprints26hyd-1270` | **Region:** `asia-south1` (billing linked)
- **Budget Cap:** \$5/month (`NEON_THINKING_LEVEL` defaults to `low` to protect spend & latency)
- **Service Model:** Strictly stateless FastAPI backend + single-page HTML/CSS/JS frontend (`static/index.html`)
- **Explicit Exclusions:** NO database (no Firestore/BigQuery/SQL), NO auth, NO RAG/vector search, NO heavy CI/CD (no `cloudbuild.yaml` or `infra/teardown.sh`).
- **SDK & Secrets Policy:** Official `google-genai>=3.8.0` SDK reading `GEMINI_API_KEY` strictly from `os.environ` only (no Vertex AI wrapper, no `GOOGLE_API_KEY` fallback, no hardcoded keys, no static mockups).
- **Zero Static Mockups:** No canned paper responses, no fake confidence numbers, no simulated model outputs in production code paths.

## Educational & XAI Pillars
1. **EDM (Educational Data Mining):** Ordered prerequisite dependency checklist (3–5 concepts) with explicit dependency links and mastery checkboxes gating downstream coaching.
2. **LAK / XAI (Learning Analytics & Explainable AI):** Every `gemini-decision-2` call returns calibrated `value` / probability distribution + `confidence`, rendered inside a collapsible **"Why did PAL decide this?"** drawer.
3. **AIED (AI in Education):** `gemini-4-neon` delivers Socratic scaffolding and guiding questions in **English (`en`)**, **Hindi (`hi`)**, or **Hinglish (`hinglish`)** using everyday Indian analogies—never dumping full answers.
4. **Failure-Mode Honesty:** Surface all degraded states explicitly via typed response status (`ok`, `input-required`, `degraded`), HTTP code, and UI banners:
   - Missing `GEMINI_API_KEY` -> `503` (`degraded`)
   - Upstream HTTP errors / timeouts -> `502` / `504` (`degraded`) with status + message
   - Quota / rate limit (`429` / `RESOURCE_EXHAUSTED`) -> `429` (`degraded`)
   - Low calibrated confidence (`< 0.70`) or dependency value (`< 0.60`) -> `input-required` (or `degraded` with explicit flag)
   - Unstated (`null`) or unverified verbatim anchors -> explicitly flagged in Stage 1 and Stage 4

## 4-Stage Pipeline Specification

| Stage | Route | Models | Output & Server-Side Verification |
| --- | --- | --- | --- |
| 1 | `POST /api/decode` | `gemini-4-neon` | Strict JSON: `problem`, `core_idea`, `method`, `limitations[]` as `{claim, verbatim_anchor \| null}`. Server-side normalized substring grounding check flags `unstated` (`null`) and `unverified` anchors. |
| 2 | `POST /api/prereqs` | `gemini-4-neon` + `gemini-decision-2` | Extract 3–5 ordered prerequisites with dependency links; single forward-pass `gemini-decision-2` calibration (`noul` with `true_description`/`false_description` criteria + `score` difficulty rubric) into XAI drawer. |
| 3 | `POST /api/scaffold` | `gemini-decision-2` + `gemini-4-neon` | Scoped strictly to `unchecked_prereqs` in EN/HI/Hinglish with everyday Indian analogies + `gemini-decision-2` scaffold-depth (`choice`) and gap severity (`score`) telemetry. |
| 4 | `POST /api/coach` | Python Gate -> `gemini-decision-2` + `gemini-4-neon` | **Python gate first:** returns `input-required` if `unchecked_prereqs` non-empty, missing calibration, `confidence < 0.70`, or `value < 0.60` (0 model calls). Otherwise `gemini-decision-2` selects Socratic move + `gemini-4-neon` returns **exactly 1** guiding question, self-check rubric, and source-grounded `focus_anchor`. Server validates single question, no answer dump, and zero ungrounded citations outside Stage 1 `source_text`. |

## SDK Surface (`google-genai>=3.8.0`, `v1beta`)
- Client: `genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 60_000})` (explicitly no Vertex AI)
- Reasoning (`gemini-4-neon`): `client.interactions.create(..., store=False)` with `response_format={"type": "text", "mime_type": "application/json", "schema": ...}` and `generation_config={"thinking_level": NEON_THINKING_LEVEL}` (default `"low"` for \$5/month budget cap; \$3/1M input, \$15/1M output incl. thinking)
- Decisions (`gemini-decision-2`): `client.decisions.create(model="gemini-decision-2", input=..., questions=...)` (\$0.10/1M input, 0 output tokens)

## Non-Functional & Deployment Goals
- Stateless: all pipeline state lives in browser memory and is passed explicitly on each POST request; `store=False` prevents server-side interaction retention.
- Cloud Run ready: `Dockerfile` binds `uvicorn` to `0.0.0.0:$PORT` (default `8080`).
- Verification: `smoke_test.py` tests (1) blocked prereqs / low confidence / low value -> `input-required` (0 SDK calls), (2) unlocked Socratic refusal check (exactly 1 question, no final answer dump, no ungrounded citations outside Stage 1 `source_text`), (3) `noul` criteria schema + Stage 1/3 + failure-mode honesty. Supports both hermetic local test mode and `--live-url` mode against a live server.
