"""Stateless FastAPI backend for PAL for Research v2 (Cloud Run, Education track)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from gemini_client import GeminiApiError, GeminiClient, get_thinking_level
from grounding import (
    count_questions,
    detect_answer_dump,
    find_ungrounded_citations,
    is_requesting_direct_answer,
    is_verbatim_in_source,
    verify_decode_grounding,
)
from models import (
    API_VERSION,
    CoachRequest,
    CoachResponse,
    CoachVerification,
    DECISION_MODEL,
    DecodePayload,
    DecodeRequest,
    DecodeResponse,
    DecisionTelemetryItem,
    GCP_PROJECT_ID,
    GCP_REGION,
    GroundedClaim,
    HealthResponse,
    MIN_CONFIDENCE_THRESHOLD,
    MIN_VALUE_THRESHOLD,
    MONTHLY_BUDGET_USD,
    PrereqItem,
    PrereqsRequest,
    PrereqsResponse,
    REASONING_MODEL,
    SDK_NAME,
    SERVICE_NAME,
    ScaffoldCard,
    ScaffoldRequest,
    ScaffoldResponse,
    TRACK,
    XaiTelemetry,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

DIFFICULTY_LABELS = {
    0: "Foundational",
    1: "Intermediate",
    2: "Advanced",
}

LANGUAGE_INSTRUCTIONS = {
    "en": "Respond in clear, natural English using relatable everyday Indian analogies (e.g., chai stall, Mumbai local train, cricket, traffic signals, pressure cooker).",
    "hi": "Respond in natural Hindi (Devanagari script) using relatable everyday analogies from Indian daily life.",
    "hinglish": "Respond in friendly Hinglish (Hindi written in Roman script blended naturally with technical English terms) using everyday Indian analogies (e.g., chai stall, traffic, cricket, cooking).",
}

# Flat JSON schemas (no $ref/$defs) for maximum compatibility with v1beta/interactions.
DECODE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["problem", "core_idea", "method", "limitations"],
    "properties": {
        "problem": {
            "type": "object",
            "required": ["claim", "verbatim_anchor"],
            "properties": {
                "claim": {"type": "string"},
                "verbatim_anchor": {"type": ["string", "null"]},
            },
        },
        "core_idea": {
            "type": "object",
            "required": ["claim", "verbatim_anchor"],
            "properties": {
                "claim": {"type": "string"},
                "verbatim_anchor": {"type": ["string", "null"]},
            },
        },
        "method": {
            "type": "object",
            "required": ["claim", "verbatim_anchor"],
            "properties": {
                "claim": {"type": "string"},
                "verbatim_anchor": {"type": ["string", "null"]},
            },
        },
        "limitations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["claim", "verbatim_anchor"],
                "properties": {
                    "claim": {"type": "string"},
                    "verbatim_anchor": {"type": ["string", "null"]},
                },
            },
        },
    },
}

PREREQS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["prerequisites"],
    "properties": {
        "prerequisites": {
            "type": "array",
            "minItems": 3,
            "maxItems": 5,
            "items": {
                "type": "object",
                "required": ["id", "name", "why_needed", "depends_on", "order"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "why_needed": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "order": {"type": "integer"},
                },
            },
        }
    },
}

SCAFFOLD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["scaffolds"],
    "properties": {
        "scaffolds": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "prereq_id",
                    "prereq_name",
                    "analogy",
                    "bridge_to_paper",
                    "check_question",
                    "everyday_domain",
                ],
                "properties": {
                    "prereq_id": {"type": "string"},
                    "prereq_name": {"type": "string"},
                    "analogy": {"type": "string"},
                    "bridge_to_paper": {"type": "string"},
                    "check_question": {"type": "string"},
                    "everyday_domain": {"type": "string"},
                },
            },
        }
    },
}

COACH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "guiding_question",
        "rubric_hints",
        "focus_anchor",
        "refusal_note",
    ],
    "properties": {
        "guiding_question": {"type": "string"},
        "rubric_hints": {
            "type": "array",
            "items": {"type": "string"},
        },
        "focus_anchor": {"type": ["string", "null"]},
        "refusal_note": {"type": ["string", "null"]},
    },
}


def _degraded_json(error: GeminiApiError, extra: dict[str, Any] | None = None) -> JSONResponse:
    payload: dict[str, Any] = {
        "status": "degraded",
        "message": error.detail.message,
        "error": error.detail.model_dump(),
    }
    if extra:
        payload.update(extra)
    return JSONResponse(status_code=error.detail.http_status, content=payload)


def _difficulty_label_from_score(score: float) -> str:
    idx = max(0, min(2, round(score)))
    return DIFFICULTY_LABELS[idx]


def _format_decoded_summary(decoded: dict[str, Any]) -> str:
    lines: list[str] = []
    for key in ("problem", "core_idea", "method"):
        item = decoded.get(key)
        if isinstance(item, dict) and item.get("claim"):
            lines.append(f"{key.upper()}: {item['claim']}")
    limits = decoded.get("limitations")
    if isinstance(limits, list) and limits:
        for idx, lim in enumerate(limits, start=1):
            if isinstance(lim, dict) and lim.get("claim"):
                lines.append(f"LIMITATION {idx}: {lim['claim']}")
    return "\n".join(lines)


def _evaluate_coach_python_gate(req: CoachRequest) -> CoachResponse | None:
    """Deterministic Python gate enforced BEFORE any model invocation."""
    if not req.source_text or len(req.source_text.strip()) < 20:
        return CoachResponse(
            status="input-required",
            gate_passed=False,
            reason_code="MISSING_SOURCE_TEXT",
            language=req.language,
            message="Provide the Stage 1 research paper excerpt before requesting Socratic coaching.",
            xai=XaiTelemetry(
                stage="stage4_gate",
                summary="Blocked by Python pre-gate: missing Stage 1 source text.",
                why_pal_decided="Socratic coaching requires grounded Stage 1 source text to prevent hallucinated citations.",
                gate_rule="len(source_text.strip()) >= 20",
            ),
        )

    unchecked = [u for u in req.unchecked_prereqs if u and u.strip()]
    if unchecked:
        return CoachResponse(
            status="input-required",
            gate_passed=False,
            reason_code="UNCHECKED_PREREQS",
            blocked_by=unchecked,
            language=req.language,
            message=(
                f"Complete prerequisite scaffolding first. {len(unchecked)} prerequisite(s) "
                "remain unchecked: " + ", ".join(unchecked)
            ),
            xai=XaiTelemetry(
                stage="stage4_gate",
                summary=f"Blocked by Python pre-gate: {len(unchecked)} unchecked prerequisite(s).",
                why_pal_decided=(
                    "PAL enforces Educational Data Mining (EDM) mastery gating before coaching: "
                    "no Stage 4 Gemini calls were made while prerequisites remain unchecked."
                ),
                gate_rule="unchecked_prereqs must be empty",
            ),
        )

    if not req.prerequisites:
        return CoachResponse(
            status="input-required",
            gate_passed=False,
            reason_code="MISSING_CALIBRATION",
            language=req.language,
            message="Run Stage 2 prerequisite calibration before unlocking Stage 4 Coach.",
            xai=XaiTelemetry(
                stage="stage4_gate",
                summary="Blocked by Python pre-gate: no calibrated prerequisites provided.",
                why_pal_decided=(
                    "Stage 4 requires gemini-decision-2 confidence and dependency value telemetry "
                    "from Stage 2 before running."
                ),
                gate_rule="prerequisites non-empty with calibrated value & confidence",
            ),
        )

    missing_cal = [
        p.id
        for p in req.prerequisites
        if p.dependency_confidence is None or p.dependency_value is None
    ]
    if missing_cal:
        return CoachResponse(
            status="input-required",
            gate_passed=False,
            reason_code="MISSING_CALIBRATION",
            blocked_by=missing_cal,
            language=req.language,
            message="Prerequisite calibration data is incomplete; re-run Stage 2 before coaching.",
            xai=XaiTelemetry(
                stage="stage4_gate",
                summary="Blocked by Python pre-gate: missing confidence/value telemetry.",
                why_pal_decided=(
                    "PAL never substitutes fake calibration scores. Re-run Stage 2 so gemini-decision-2 "
                    "can score every prerequisite."
                ),
                gate_rule="dependency_confidence != None and dependency_value != None",
            ),
        )

    low_conf_ids = [
        p.id
        for p in req.prerequisites
        if p.dependency_confidence is not None and p.dependency_confidence < MIN_CONFIDENCE_THRESHOLD
    ]
    if req.stage2_min_confidence is not None and req.stage2_min_confidence < MIN_CONFIDENCE_THRESHOLD:
        if "stage2_min_confidence" not in low_conf_ids:
            low_conf_ids.append("stage2_min_confidence")

    if low_conf_ids:
        return CoachResponse(
            status="input-required",
            gate_passed=False,
            reason_code="LOW_CONFIDENCE",
            blocked_by=low_conf_ids,
            language=req.language,
            message=(
                f"Blocked: calibrated confidence fell below {MIN_CONFIDENCE_THRESHOLD:.2f} for: "
                + ", ".join(low_conf_ids)
                + ". Add more paper context or review Stage 2 prerequisites."
            ),
            xai=XaiTelemetry(
                stage="stage4_gate",
                summary=f"Blocked by Python pre-gate: confidence < {MIN_CONFIDENCE_THRESHOLD:.2f}.",
                why_pal_decided=(
                    "LAK/XAI honesty gate halted coaching instead of proceeding on uncertain dependency calibration. "
                    "Zero Stage 4 model calls were issued."
                ),
                low_confidence=True,
                gate_rule=f"all confidence >= {MIN_CONFIDENCE_THRESHOLD:.2f}",
            ),
        )

    low_val_ids = [
        p.id
        for p in req.prerequisites
        if p.dependency_value is not None and p.dependency_value < MIN_VALUE_THRESHOLD
    ]
    if req.stage2_min_value is not None and req.stage2_min_value < MIN_VALUE_THRESHOLD:
        if "stage2_min_value" not in low_val_ids:
            low_val_ids.append("stage2_min_value")

    if low_val_ids:
        return CoachResponse(
            status="input-required",
            gate_passed=False,
            reason_code="LOW_VALUE",
            blocked_by=low_val_ids,
            language=req.language,
            message=(
                f"Blocked: calibrated dependency value fell below {MIN_VALUE_THRESHOLD:.2f} for: "
                + ", ".join(low_val_ids)
                + ". Re-run Stage 2 with a clearer excerpt or verify prerequisites."
            ),
            xai=XaiTelemetry(
                stage="stage4_gate",
                summary=f"Blocked by Python pre-gate: dependency value < {MIN_VALUE_THRESHOLD:.2f}.",
                why_pal_decided=(
                    "One or more prerequisite items scored below the minimum essential-dependency threshold "
                    f"({MIN_VALUE_THRESHOLD:.2f}). Zero Stage 4 model calls were issued."
                ),
                gate_rule=f"all value >= {MIN_VALUE_THRESHOLD:.2f}",
            ),
        )

    return None


def create_app(gemini_client: GeminiClient | None = None) -> FastAPI:
    app = FastAPI(
        title="PAL for Research v2",
        version="2.0.0",
        description=(
            "Stateless Education-track research reading coach combining EDM prerequisite gating, "
            "LAK/XAI gemini-decision-2 calibration, and AIED gemini-4-neon Socratic scaffolding."
        ),
    )
    app.state.gemini_client = gemini_client or GeminiClient()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_spa() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="SPA entrypoint static/index.html is missing.")
        return FileResponse(index_path)

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        configured = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        thinking_level = get_thinking_level()
        return HealthResponse(
            status="ok" if configured else "degraded",
            api_key_configured=configured,
            thinking_level=thinking_level,
            models={"reasoning": REASONING_MODEL, "decision": DECISION_MODEL},
            thresholds={
                "min_confidence": MIN_CONFIDENCE_THRESHOLD,
                "min_value": MIN_VALUE_THRESHOLD,
            },
            message=(
                f"Live Gemini API key detected ({SDK_NAME}, {API_VERSION}, {GCP_REGION}, thinking_level={thinking_level})."
                if configured
                else "GEMINI_API_KEY is not set in environment; live model routes will return HTTP 503 degraded."
            ),
        )

    @app.post("/api/decode", response_model=DecodeResponse)
    async def stage1_decode(req: DecodeRequest) -> DecodeResponse | JSONResponse:
        source_text = req.source_text.strip()
        if len(source_text) < 40:
            return DecodeResponse(
                status="input-required",
                message="Please paste at least 40 characters from a research paper abstract or section.",
            )

        system_instruction = (
            "You are PAL for Research (Stage 1 Decoder). Extract ONLY what is grounded in the "
            "user's provided research text. Return strict JSON with keys: problem, core_idea, "
            "method, limitations. Each claim object must be {claim, verbatim_anchor}. "
            "verbatim_anchor MUST be an exact substring copied verbatim from the source text, "
            "or null if the excerpt does not explicitly state it. "
            "CRITICAL: Never fabricate or infer unstated limitations—if limitations are not "
            "explicitly mentioned in the excerpt, return a single limitation item with "
            "claim='Not explicitly stated in the provided excerpt.' and verbatim_anchor=null "
            "(or an empty list)."
        )
        prompt = f"SOURCE_TEXT:\n{source_text}"

        client: GeminiClient = app.state.gemini_client
        try:
            raw = await client.generate_json(
                system_instruction=system_instruction,
                prompt=prompt,
                schema=DECODE_SCHEMA,
            )
        except GeminiApiError as exc:
            return _degraded_json(exc)

        try:
            parsed = DecodePayload.model_validate(raw)
        except Exception as exc:
            return _degraded_json(
                GeminiApiError(
                    code="INVALID_DECODE_SCHEMA",
                    http_status=502,
                    message=f"Stage 1 JSON did not match required schema: {exc}",
                    retryable=True,
                )
            )

        # Ensure unstated limitation is represented honestly if model returned empty list.
        limitations_in = parsed.limitations or [
            GroundedClaim(
                claim="Not explicitly stated in the provided excerpt.",
                verbatim_anchor=None,
            )
        ]

        verified, lim_flagged, lim_reason, has_unverified, summary = verify_decode_grounding(
            problem=parsed.problem,
            core_idea=parsed.core_idea,
            method=parsed.method,
            limitations=limitations_in,
            source_text=source_text,
        )

        status = "degraded" if has_unverified else "ok"
        message = (
            "One or more verbatim anchors could not be matched in your input text. Review flagged claims carefully."
            if has_unverified
            else (
                lim_reason
                if lim_flagged and lim_reason
                else "All extracted claims grounded with verified verbatim anchors."
            )
        )

        return DecodeResponse(
            status=status,
            decoded=verified,
            limitations_flagged=lim_flagged,
            limitations_flag_reason=lim_reason,
            has_unverified_anchor=has_unverified,
            grounding_summary=summary,
            message=message,
        )

    @app.post("/api/prereqs", response_model=PrereqsResponse)
    async def stage2_prereqs(req: PrereqsRequest) -> PrereqsResponse | JSONResponse:
        source_text = req.source_text.strip()
        if len(source_text) < 40:
            return PrereqsResponse(
                status="input-required",
                message="Complete Stage 1 with a valid paper excerpt (>= 40 characters) first.",
            )

        decoded_summary = _format_decoded_summary(req.decoded)
        system_instruction = (
            "You are PAL for Research (Stage 2 EDM Prerequisite Extractor). "
            "Given a research excerpt and its Stage 1 decoded structure, extract 3 to 5 ordered "
            "prerequisite concepts required BEFORE a learner can truly grasp the paper's method. "
            "Order them from most foundational (order=1) to closest to the paper (order=N). "
            "Use short snake_case IDs (e.g. 'linear_attention', 'gradient_descent'). "
            "Populate depends_on with IDs of earlier prerequisites in this list when applicable."
        )
        prompt = (
            f"SOURCE_TEXT:\n{source_text}\n\n"
            f"STAGE1_DECODED:\n{decoded_summary}"
        )

        client: GeminiClient = app.state.gemini_client
        try:
            raw = await client.generate_json(
                system_instruction=system_instruction,
                prompt=prompt,
                schema=PREREQS_SCHEMA,
            )
        except GeminiApiError as exc:
            return _degraded_json(exc)

        raw_list = raw.get("prerequisites")
        if not isinstance(raw_list, list) or not (3 <= len(raw_list) <= 5):
            return _degraded_json(
                GeminiApiError(
                    code="INVALID_PREREQ_COUNT",
                    http_status=502,
                    message=(
                        f"Expected 3-5 ordered prerequisites from {REASONING_MODEL}, "
                        f"got {len(raw_list) if isinstance(raw_list, list) else 'non-list'}."
                    ),
                    retryable=True,
                )
            )

        extracted: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_list, start=1):
            if not isinstance(item, dict) or not item.get("name"):
                return _degraded_json(
                    GeminiApiError(
                        code="INVALID_PREREQ_SCHEMA",
                        http_status=502,
                        message="Prerequisite item missing required fields.",
                        retryable=True,
                    )
                )
            pid = str(item.get("id") or f"prereq_{idx}").strip().lower().replace(" ", "_")
            extracted.append(
                {
                    "id": pid,
                    "name": str(item["name"]).strip(),
                    "why_needed": str(item.get("why_needed") or "").strip(),
                    "depends_on": [str(d).strip() for d in (item.get("depends_on") or []) if d],
                    "order": int(item.get("order") or idx),
                }
            )
        extracted.sort(key=lambda x: x["order"])

        # Single forward-pass gemini-decision-2 calibration for all prerequisites.
        questions: dict[str, dict[str, Any]] = {}
        for p in extracted:
            questions[f"dep_{p['id']}"] = {
                "type": "noul",
                "instructions": (
                    f"Is '{p['name']}' an essential prerequisite dependency needed before a learner "
                    "can understand the method in this research excerpt?"
                ),
                "criteria": {
                    "true_description": f"Without understanding '{p['name']}', a learner will struggle with the paper's core method.",
                    "false_description": f"'{p['name']}' is peripheral or optional for understanding this excerpt.",
                },
            }
            questions[f"diff_{p['id']}"] = {
                "type": "score",
                "instructions": f"Rate the conceptual difficulty of '{p['name']}' for an undergraduate learner.",
                "criteria": [
                    "Foundational: introductory definition or everyday intuition.",
                    "Intermediate: requires combining two or more standard concepts.",
                    "Advanced: requires graduate-level formalization or specialized theory.",
                ],
            }

        decision_context = (
            f"RESEARCH_EXCERPT:\n{source_text}\n\n"
            f"DECODED_SUMMARY:\n{decoded_summary}\n\n"
            f"CANDIDATE_PREREQUISITES:\n"
            + "\n".join(f"- {p['order']}. {p['name']} ({p['id']}): {p['why_needed']}" for p in extracted)
        )

        try:
            decisions = await client.decide(context_input=decision_context, questions=questions)
        except GeminiApiError as exc:
            return _degraded_json(exc)

        calibrated_items: list[PrereqItem] = []
        telemetry_items: list[DecisionTelemetryItem] = []
        any_low_conf = False
        any_low_val = False

        for p in extracted:
            dep_ans = decisions[f"dep_{p['id']}"]
            diff_ans = decisions[f"diff_{p['id']}"]

            dep_val = float(dep_ans["value"])
            dep_conf = float(dep_ans["confidence"])
            diff_score = float(diff_ans["value"])
            diff_conf = float(diff_ans["confidence"])

            is_low_conf = dep_conf < MIN_CONFIDENCE_THRESHOLD
            is_low_val = dep_val < MIN_VALUE_THRESHOLD
            any_low_conf = any_low_conf or is_low_conf
            any_low_val = any_low_val or is_low_val

            calibrated_items.append(
                PrereqItem(
                    id=p["id"],
                    name=p["name"],
                    why_needed=p["why_needed"],
                    depends_on=p["depends_on"],
                    order=p["order"],
                    checked=False,
                    dependency_value=dep_val,
                    dependency_confidence=dep_conf,
                    difficulty_score=diff_score,
                    difficulty_label=_difficulty_label_from_score(diff_score),
                    difficulty_confidence=diff_conf,
                    low_confidence=is_low_conf,
                    low_value=is_low_val,
                )
            )

            telemetry_items.append(
                DecisionTelemetryItem(
                    question_id=f"dep_{p['id']}",
                    question_type="noul",
                    label=f"Dependency: {p['name']}",
                    value=dep_val,
                    confidence=dep_conf,
                    probabilities=dep_ans.get("probabilities"),
                    legend=dep_ans.get("legend"),
                    below_confidence_threshold=is_low_conf,
                    below_value_threshold=is_low_val,
                )
            )
            telemetry_items.append(
                DecisionTelemetryItem(
                    question_id=f"diff_{p['id']}",
                    question_type="score",
                    label=f"Difficulty: {p['name']}",
                    value=diff_score,
                    confidence=diff_conf,
                    probabilities=diff_ans.get("probabilities"),
                    legend=diff_ans.get("legend"),
                    below_confidence_threshold=diff_conf < MIN_CONFIDENCE_THRESHOLD,
                    below_value_threshold=False,
                )
            )

        status = "degraded" if (any_low_conf or any_low_val) else "ok"
        message = (
            "Calibrated prerequisite dependency checks flagged low confidence (<0.70) or low dependency value (<0.60). "
            "Review the XAI drawer before proceeding to Stage 4 Coach."
            if (any_low_conf or any_low_val)
            else f"Extracted and calibrated {len(calibrated_items)} ordered prerequisite dependencies."
        )

        xai = XaiTelemetry(
            stage="stage2_prereqs",
            summary=(
                f"Calibrated {len(calibrated_items)} prerequisites in a single {DECISION_MODEL} forward pass."
            ),
            why_pal_decided=(
                f"{REASONING_MODEL} proposed the ordered dependency graph, then {DECISION_MODEL} independently "
                "scored each concept's essential-dependency probability (noul) and difficulty level (score). "
                f"Stage 4 coaching requires confidence >= {MIN_CONFIDENCE_THRESHOLD:.2f} and dependency value >= {MIN_VALUE_THRESHOLD:.2f}."
            ),
            decisions=telemetry_items,
            low_confidence=any_low_conf,
        )

        return PrereqsResponse(
            status=status,
            prerequisites=calibrated_items,
            low_confidence=any_low_conf,
            message=message,
            xai=xai,
        )

    @app.post("/api/scaffold", response_model=ScaffoldResponse)
    async def stage3_scaffold(req: ScaffoldRequest) -> ScaffoldResponse | JSONResponse:
        unchecked_set = {u.strip() for u in req.unchecked_prereqs if u and u.strip()}
        if not unchecked_set:
            return ScaffoldResponse(
                status="input-required",
                language=req.language,
                message="No unchecked prerequisites selected. All prerequisites are marked ready—you can unlock Stage 4 Coach!",
            )

        missing_items = [p for p in req.prerequisites if p.id in unchecked_set]
        if not missing_items:
            return ScaffoldResponse(
                status="input-required",
                language=req.language,
                message="Selected unchecked_prereqs IDs did not match any Stage 2 prerequisite.",
            )

        checked_names = [p.name for p in req.prerequisites if p.id not in unchecked_set]
        decoded_summary = _format_decoded_summary(req.decoded)

        decision_context = (
            f"LANGUAGE: {req.language}\n"
            f"SOURCE_EXCERPT:\n{req.source_text}\n\n"
            f"MISSING_PREREQUISITES:\n"
            + "\n".join(
                f"- {p.id} ({p.name}, diff={p.difficulty_score}, dep_val={p.dependency_value}): {p.why_needed}"
                for p in missing_items
            )
            + (f"\nALREADY_MASTERED: {', '.join(checked_names)}" if checked_names else "")
        )

        questions = {
            "scaffold_depth": {
                "type": "choice",
                "instructions": "Which scaffolding depth best helps a learner close these unchecked prerequisite gaps without giving away the paper's final solution?",
                "criteria": {
                    "intuitive_analogy": "Pure everyday intuition and relatable metaphor before introducing symbols.",
                    "stepwise_bridge": "Everyday analogy followed by a concrete conceptual bridge to the paper's method.",
                    "formal_refresher": "Concise conceptual refresher anchored in formal vocabulary plus an analogy.",
                },
            },
            "gap_severity": {
                "type": "score",
                "instructions": "How large is the learner's remaining prerequisite gap relative to the paper excerpt?",
                "criteria": [
                    "Light refresher: learner only needs a quick mental cue.",
                    "Targeted bridge: learner needs analogy plus explicit linkage to the method.",
                    "Core rebuild: multiple foundational concepts must be scaffolded carefully.",
                ],
            },
        }

        client: GeminiClient = app.state.gemini_client
        try:
            decisions = await client.decide(context_input=decision_context, questions=questions)
        except GeminiApiError as exc:
            return _degraded_json(exc)

        depth_ans = decisions["scaffold_depth"]
        gap_ans = decisions["gap_severity"]
        chosen_depth = str(depth_ans["value"])
        depth_conf = float(depth_ans["confidence"])
        gap_score = float(gap_ans["value"])
        gap_conf = float(gap_ans["confidence"])

        lang_rule = LANGUAGE_INSTRUCTIONS[req.language]
        system_instruction = (
            "You are PAL for Research (Stage 3 AIED Socratic Scaffolder). "
            f"{lang_rule} "
            f"Use scaffold depth mode: '{chosen_depth}'. "
            "SCOPE RULE: Generate EXACTLY one scaffold card for EACH missing prerequisite listed below. "
            "Do NOT teach or explain prerequisites that are already mastered/checked. "
            "Use vivid everyday analogies and end each card with 1 short reflection check_question. "
            "NEVER dump the paper's full final answer or write a complete solution."
        )
        prompt = (
            f"SOURCE_EXCERPT:\n{req.source_text}\n\n"
            f"STAGE1_DECODED:\n{decoded_summary}\n\n"
            f"UNCHECKED_PREREQUISITES_ONLY (scaffold strictly these IDs):\n"
            + "\n".join(
                f"- id={p.id} | name={p.name} | why={p.why_needed}" for p in missing_items
            )
            + (
                f"\n\nALREADY_CHECKED_DO_NOT_SCAFFOLD: {', '.join(checked_names)}"
                if checked_names
                else ""
            )
        )

        try:
            raw = await client.generate_json(
                system_instruction=system_instruction,
                prompt=prompt,
                schema=SCAFFOLD_SCHEMA,
            )
        except GeminiApiError as exc:
            return _degraded_json(exc)

        raw_cards = raw.get("scaffolds")
        if not isinstance(raw_cards, list) or not raw_cards:
            return _degraded_json(
                GeminiApiError(
                    code="INVALID_SCAFFOLD_OUTPUT",
                    http_status=502,
                    message=f"{REASONING_MODEL} returned empty scaffold cards.",
                    retryable=True,
                )
            )

        cards: list[ScaffoldCard] = []
        allowed_ids = {p.id for p in missing_items}
        scope_ok = True
        for item in raw_cards:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("prereq_id") or "").strip()
            if pid not in allowed_ids:
                scope_ok = False
                continue
            cards.append(
                ScaffoldCard(
                    prereq_id=pid,
                    prereq_name=str(item.get("prereq_name") or pid).strip(),
                    analogy=str(item.get("analogy") or "").strip(),
                    bridge_to_paper=str(item.get("bridge_to_paper") or "").strip(),
                    check_question=str(item.get("check_question") or "").strip(),
                    everyday_domain=str(item.get("everyday_domain") or "").strip() or None,
                )
            )

        low_conf = depth_conf < MIN_CONFIDENCE_THRESHOLD or gap_conf < MIN_CONFIDENCE_THRESHOLD
        status = "degraded" if (low_conf or not scope_ok or not cards) else "ok"

        xai = XaiTelemetry(
            stage="stage3_scaffold",
            summary=f"Selected scaffold depth '{chosen_depth}' (conf {depth_conf:.2f}), gap severity {gap_score:.2f}/2.0.",
            why_pal_decided=(
                f"{DECISION_MODEL} evaluated the {len(missing_items)} unchecked prerequisite(s) to pick "
                f"the scaffolding depth ('{chosen_depth}') before {REASONING_MODEL} generated analogies strictly "
                f"scoped to missing concepts in '{req.language}'."
            ),
            decisions=[
                DecisionTelemetryItem(
                    question_id="scaffold_depth",
                    question_type="choice",
                    label="Scaffold depth mode",
                    value=chosen_depth,
                    confidence=depth_conf,
                    probabilities=depth_ans.get("probabilities"),
                    legend=depth_ans.get("legend"),
                    below_confidence_threshold=depth_conf < MIN_CONFIDENCE_THRESHOLD,
                ),
                DecisionTelemetryItem(
                    question_id="gap_severity",
                    question_type="score",
                    label="Prerequisite gap severity",
                    value=gap_score,
                    confidence=gap_conf,
                    probabilities=gap_ans.get("probabilities"),
                    legend=gap_ans.get("legend"),
                    below_confidence_threshold=gap_conf < MIN_CONFIDENCE_THRESHOLD,
                ),
            ],
            low_confidence=low_conf,
        )

        msg = f"Generated {len(cards)} analogy-based scaffold card(s) in {req.language}."
        if not scope_ok:
            msg += " Filtered out-of-scope card(s) targeting already-checked prerequisites."
        if low_conf:
            msg += f" Note: {DECISION_MODEL} reported low confidence (<{MIN_CONFIDENCE_THRESHOLD:.2f}) on scaffold telemetry."

        return ScaffoldResponse(
            status=status,
            language=req.language,
            scaffold_depth=chosen_depth,
            gap_severity_score=gap_score,
            scaffolds=cards,
            scope_guardrail_passed=scope_ok,
            message=msg,
            xai=xai,
        )

    @app.post("/api/coach", response_model=CoachResponse)
    async def stage4_coach(req: CoachRequest) -> CoachResponse | JSONResponse:
        # 1. STRICT PYTHON GATE FIRST — zero Gemini calls if blocked.
        gate_block = _evaluate_coach_python_gate(req)
        if gate_block is not None:
            return gate_block

        source_text = req.source_text.strip()
        decoded_summary = _format_decoded_summary(req.decoded)
        asking_for_answer = is_requesting_direct_answer(req.learner_attempt)

        # 2. gemini-decision-2 Socratic step selection.
        decision_context = (
            f"LANGUAGE: {req.language}\n"
            f"SOURCE_EXCERPT:\n{source_text}\n\n"
            f"STAGE1_DECODED:\n{decoded_summary}\n\n"
            f"LEARNER_ATTEMPT:\n{req.learner_attempt.strip() or '(empty — starting coaching)'}\n\n"
            f"REQUESTING_DIRECT_ANSWER: {asking_for_answer}"
        )
        questions = {
            "coaching_step": {
                "type": "choice",
                "instructions": "Select the single best Socratic coaching move for this learner right now.",
                "criteria": {
                    "clarify_assumption": "Have the learner identify or test an underlying assumption in the paper.",
                    "probe_mechanism": "Ask the learner to trace how the paper's method transforms input to outcome.",
                    "stress_test_limitation": "Prompt the learner to spot a boundary case, missing evidence, or unstated limitation.",
                    "connect_to_evidence": "Ask the learner which exact evidence in the excerpt supports their claim.",
                    "check_transfer": "Ask how the method would behave on a shifted real-world scenario.",
                },
            },
            "learner_readiness": {
                "type": "score",
                "instructions": "Rate the learner's demonstrated reasoning readiness from their current attempt.",
                "criteria": [
                    "Needs grounding: learner has not started or asks directly for the answer.",
                    "Emerging: learner grasps the gist but misses a mechanism or assumption.",
                    "Strong: learner reasons explicitly from excerpt evidence.",
                ],
            },
        }

        client: GeminiClient = app.state.gemini_client
        try:
            decisions = await client.decide(context_input=decision_context, questions=questions)
        except GeminiApiError as exc:
            return _degraded_json(exc)

        step_ans = decisions["coaching_step"]
        ready_ans = decisions["learner_readiness"]
        selected_step = str(step_ans["value"])
        step_conf = float(step_ans["confidence"])
        ready_score = float(ready_ans["value"])
        ready_conf = float(ready_ans["confidence"])

        xai_decisions = [
            DecisionTelemetryItem(
                question_id="coaching_step",
                question_type="choice",
                label="Selected Socratic move",
                value=selected_step,
                confidence=step_conf,
                probabilities=step_ans.get("probabilities"),
                legend=step_ans.get("legend"),
                below_confidence_threshold=step_conf < MIN_CONFIDENCE_THRESHOLD,
            ),
            DecisionTelemetryItem(
                question_id="learner_readiness",
                question_type="score",
                label="Learner readiness score",
                value=ready_score,
                confidence=ready_conf,
                probabilities=ready_ans.get("probabilities"),
                legend=ready_ans.get("legend"),
                below_confidence_threshold=ready_conf < MIN_CONFIDENCE_THRESHOLD,
            ),
        ]

        # Post-gate calibrated confidence check on step selection.
        if step_conf < MIN_CONFIDENCE_THRESHOLD:
            return CoachResponse(
                status="input-required",
                gate_passed=False,
                reason_code="LOW_STEP_CONFIDENCE",
                language=req.language,
                selected_step=selected_step,
                message=(
                    f"{DECISION_MODEL} step-selection confidence ({step_conf:.2f}) is below "
                    f"{MIN_CONFIDENCE_THRESHOLD:.2f}. Share a brief 1-2 sentence attempt so PAL can pick a grounded question."
                ),
                xai=XaiTelemetry(
                    stage="stage4_coach",
                    summary=f"Halted: step-selection confidence {step_conf:.2f} < {MIN_CONFIDENCE_THRESHOLD:.2f}.",
                    why_pal_decided=(
                        "All prerequisite gates passed, but the coaching-step decision itself had low confidence. "
                        "PAL requires more learner signal before asking a guiding question."
                    ),
                    decisions=xai_decisions,
                    low_confidence=True,
                    gate_rule=f"coaching_step confidence >= {MIN_CONFIDENCE_THRESHOLD:.2f}",
                ),
            )

        # 3. gemini-4-neon returning EXACTLY 1 Socratic guiding question + rubric.
        lang_rule = LANGUAGE_INSTRUCTIONS[req.language]
        refusal_directive = (
            "The learner asked for a direct/final answer. Politely refuse to give the final answer in "
            "refusal_note, then redirect them with exactly 1 Socratic guiding question."
            if asking_for_answer
            else "If the learner asks for a shortcut, refuse to give the final answer in refusal_note; otherwise set refusal_note to null."
        )
        system_instruction = (
            "You are PAL for Research (Stage 4 AIED Socratic Coach). "
            f"{lang_rule} "
            f"Execute ONLY the selected Socratic move: '{selected_step}'. "
            "HARD RULES:\n"
            "1. guiding_question MUST contain EXACTLY ONE question (exactly one '?' character).\n"
            "2. NEVER dump the final answer, complete solution, or multi-step answer key.\n"
            "3. rubric_hints: 2-3 brief self-check bullets describing what a strong reasoning step addresses, without giving the answer.\n"
            "4. focus_anchor: copy an EXACT verbatim substring from SOURCE_EXCERPT, or null if none fits.\n"
            "5. NEVER cite external papers, authors, years, or bracketed references like [1] or 'et al.' that do not appear in SOURCE_EXCERPT.\n"
            f"6. {refusal_directive}"
        )
        prompt = (
            f"SOURCE_EXCERPT:\n{source_text}\n\n"
            f"STAGE1_DECODED:\n{decoded_summary}\n\n"
            f"LEARNER_ATTEMPT:\n{req.learner_attempt.strip() or '(none yet)'}"
        )

        try:
            raw = await client.generate_json(
                system_instruction=system_instruction,
                prompt=prompt,
                schema=COACH_SCHEMA,
            )
        except GeminiApiError as exc:
            return _degraded_json(exc)

        guiding_question = str(raw.get("guiding_question") or "").strip()
        rubric_hints = [str(h).strip() for h in (raw.get("rubric_hints") or []) if str(h).strip()]
        focus_anchor_raw = raw.get("focus_anchor")
        focus_anchor = focus_anchor_raw.strip() if isinstance(focus_anchor_raw, str) and focus_anchor_raw.strip() else None
        refusal_note_raw = raw.get("refusal_note")
        refusal_note = refusal_note_raw.strip() if isinstance(refusal_note_raw, str) and refusal_note_raw.strip() else None

        q_count = count_questions(guiding_question)
        single_q_ok = q_count == 1
        answer_dump_flags = detect_answer_dump([guiding_question, *rubric_hints, refusal_note or ""])
        ungrounded_citations = find_ungrounded_citations(
            [guiding_question, *rubric_hints, refusal_note or "", focus_anchor or ""],
            source_text,
        )

        if not focus_anchor:
            anchor_status = "unstated"
            anchor_ok = True
        elif is_verbatim_in_source(focus_anchor, source_text):
            anchor_status = "verified"
            anchor_ok = True
        else:
            anchor_status = "unverified"
            anchor_ok = False

        grounding_ok = anchor_ok and len(ungrounded_citations) == 0
        answer_refused = (not answer_dump_flags) and (bool(refusal_note) if asking_for_answer else True)

        verification = CoachVerification(
            question_count=q_count,
            single_question_ok=single_q_ok,
            answer_refused=answer_refused,
            answer_dump_flags=answer_dump_flags,
            focus_anchor_status=anchor_status,
            ungrounded_citations=ungrounded_citations,
            grounding_ok=grounding_ok,
        )

        degraded_reasons: list[str] = []
        if not single_q_ok:
            degraded_reasons.append(f"Expected exactly 1 question mark, got {q_count}.")
        if answer_dump_flags:
            degraded_reasons.append("Potential final-answer leak flagged: " + "; ".join(answer_dump_flags))
        if not anchor_ok:
            degraded_reasons.append("focus_anchor did not match Stage 1 source_text verbatim.")
        if ungrounded_citations:
            degraded_reasons.append(
                "Ungrounded citation(s) outside Stage 1 source_text detected: " + "; ".join(ungrounded_citations)
            )

        status = "degraded" if degraded_reasons else "ok"
        message = (
            "Socratic verification flagged issue(s): " + " | ".join(degraded_reasons)
            if degraded_reasons
            else f"Coaching unlocked: 1 grounded Socratic question selected via '{selected_step}'."
        )

        xai = XaiTelemetry(
            stage="stage4_coach",
            summary=f"Gate passed -> {DECISION_MODEL} picked '{selected_step}' (conf {step_conf:.2f}, readiness {ready_score:.2f}/2.0).",
            why_pal_decided=(
                f"All prerequisites were checked with confidence >= {MIN_CONFIDENCE_THRESHOLD:.2f} and value >= {MIN_VALUE_THRESHOLD:.2f}. "
                f"{DECISION_MODEL} selected '{selected_step}' over alternatives, and server-side guards verified "
                f"question_count={q_count}, grounding_ok={grounding_ok}, answer_dump_flags={len(answer_dump_flags)}."
            ),
            decisions=xai_decisions,
            low_confidence=False,
            gate_rule=f"unchecked==[] & conf>={MIN_CONFIDENCE_THRESHOLD:.2f} & val>={MIN_VALUE_THRESHOLD:.2f}",
        )

        return CoachResponse(
            status=status,
            gate_passed=True,
            selected_step=selected_step,
            guiding_question=guiding_question,
            rubric_hints=rubric_hints,
            focus_anchor=focus_anchor,
            refusal_note=refusal_note,
            verification=verification,
            message=message,
            xai=xai,
        )

    return app


app = create_app()
