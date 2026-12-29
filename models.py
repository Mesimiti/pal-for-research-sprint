"""Pydantic v2 schemas, constants, and status envelopes for PAL for Research v2."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

GCP_PROJECT_ID = "gemini-sprints26hyd-1270"
GCP_REGION = "asia-south1"
MONTHLY_BUDGET_USD = 5
TRACK = "Education"
SERVICE_NAME = "pal-for-research-v2"

REASONING_MODEL = "gemini-4-neon"
DECISION_MODEL = "gemini-decision-2"
SDK_NAME = "google-genai"
API_VERSION = "v1beta"
DEFAULT_THINKING_LEVEL = "low"
VALID_THINKING_LEVELS = ("low", "medium", "high", "xhigh")

MIN_CONFIDENCE_THRESHOLD = 0.70
MIN_VALUE_THRESHOLD = 0.60

StatusType = Literal["ok", "input-required", "degraded"]
LanguageType = Literal["en", "hi", "hinglish"]
GroundingStatus = Literal["verified", "unverified", "unstated"]


class ApiErrorDetail(BaseModel):
    code: str
    http_status: int
    upstream_status: int | None = None
    message: str
    retryable: bool = False


class DecisionTelemetryItem(BaseModel):
    question_id: str
    question_type: Literal["noul", "choice", "score"]
    label: str
    value: float | str
    confidence: float
    probabilities: dict[str, float] | None = None
    legend: dict[str, str] | None = None
    below_confidence_threshold: bool = False
    below_value_threshold: bool = False


class XaiTelemetry(BaseModel):
    model: str = DECISION_MODEL
    stage: str
    summary: str
    why_pal_decided: str
    thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "min_confidence": MIN_CONFIDENCE_THRESHOLD,
            "min_value": MIN_VALUE_THRESHOLD,
        }
    )
    decisions: list[DecisionTelemetryItem] = Field(default_factory=list)
    low_confidence: bool = False
    gate_rule: str | None = None


class GroundedClaim(BaseModel):
    claim: str
    verbatim_anchor: str | None = None


class VerifiedClaim(BaseModel):
    claim: str
    verbatim_anchor: str | None = None
    grounding_status: GroundingStatus
    verified: bool
    note: str | None = None


class DecodePayload(BaseModel):
    problem: GroundedClaim
    core_idea: GroundedClaim
    method: GroundedClaim
    limitations: list[GroundedClaim] = Field(default_factory=list)


class VerifiedDecodePayload(BaseModel):
    problem: VerifiedClaim
    core_idea: VerifiedClaim
    method: VerifiedClaim
    limitations: list[VerifiedClaim] = Field(default_factory=list)


class DecodeRequest(BaseModel):
    source_text: str = Field(..., description="Research paper abstract or excerpt.")


class DecodeResponse(BaseModel):
    status: StatusType
    model: str = REASONING_MODEL
    decoded: VerifiedDecodePayload | None = None
    limitations_flagged: bool = False
    limitations_flag_reason: str | None = None
    has_unverified_anchor: bool = False
    grounding_summary: str | None = None
    message: str | None = None
    error: ApiErrorDetail | None = None


class PrereqItem(BaseModel):
    id: str
    name: str
    why_needed: str
    depends_on: list[str] = Field(default_factory=list)
    order: int
    checked: bool = False
    dependency_value: float | None = None
    dependency_confidence: float | None = None
    difficulty_score: float | None = None
    difficulty_label: str | None = None
    difficulty_confidence: float | None = None
    low_confidence: bool = False
    low_value: bool = False


class PrereqsRequest(BaseModel):
    source_text: str
    decoded: dict[str, Any]


class PrereqsResponse(BaseModel):
    status: StatusType
    reasoning_model: str = REASONING_MODEL
    decision_model: str = DECISION_MODEL
    prerequisites: list[PrereqItem] = Field(default_factory=list)
    low_confidence: bool = False
    message: str | None = None
    xai: XaiTelemetry | None = None
    error: ApiErrorDetail | None = None


class ScaffoldCard(BaseModel):
    prereq_id: str
    prereq_name: str
    analogy: str
    bridge_to_paper: str
    check_question: str
    everyday_domain: str | None = None


class ScaffoldRequest(BaseModel):
    source_text: str
    decoded: dict[str, Any]
    prerequisites: list[PrereqItem]
    unchecked_prereqs: list[str]
    language: LanguageType = "en"


class ScaffoldResponse(BaseModel):
    status: StatusType
    reasoning_model: str = REASONING_MODEL
    decision_model: str = DECISION_MODEL
    language: LanguageType = "en"
    scaffold_depth: str | None = None
    gap_severity_score: float | None = None
    scaffolds: list[ScaffoldCard] = Field(default_factory=list)
    scope_guardrail_passed: bool = True
    message: str | None = None
    xai: XaiTelemetry | None = None
    error: ApiErrorDetail | None = None


class CoachRequest(BaseModel):
    source_text: str
    decoded: dict[str, Any]
    prerequisites: list[PrereqItem] = Field(default_factory=list)
    unchecked_prereqs: list[str] = Field(default_factory=list)
    learner_attempt: str = ""
    language: LanguageType = "en"
    stage2_min_confidence: float | None = None
    stage2_min_value: float | None = None


class CoachVerification(BaseModel):
    question_count: int
    single_question_ok: bool
    answer_refused: bool
    answer_dump_flags: list[str] = Field(default_factory=list)
    focus_anchor_status: GroundingStatus
    ungrounded_citations: list[str] = Field(default_factory=list)
    grounding_ok: bool


class CoachResponse(BaseModel):
    status: StatusType
    gate_passed: bool
    reason_code: str | None = None
    blocked_by: list[str] = Field(default_factory=list)
    reasoning_model: str = REASONING_MODEL
    decision_model: str = DECISION_MODEL
    language: LanguageType = "en"
    selected_step: str | None = None
    guiding_question: str | None = None
    rubric_hints: list[str] = Field(default_factory=list)
    focus_anchor: str | None = None
    refusal_note: str | None = None
    verification: CoachVerification | None = None
    message: str | None = None
    xai: XaiTelemetry | None = None
    error: ApiErrorDetail | None = None


class HealthResponse(BaseModel):
    status: StatusType
    service: str = SERVICE_NAME
    project: str = GCP_PROJECT_ID
    region: str = GCP_REGION
    track: str = TRACK
    sdk: str = SDK_NAME
    api_version: str = API_VERSION
    thinking_level: str = DEFAULT_THINKING_LEVEL
    monthly_budget_usd: int = MONTHLY_BUDGET_USD
    api_key_configured: bool
    models: dict[str, str]
    thresholds: dict[str, float]
    message: str
