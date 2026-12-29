"""Official google-genai SDK wrapper for Gemini 4 Neon & Gemini Decision 2 (v1beta).

Reads GEMINI_API_KEY strictly from environment variables (no Vertex AI wrapper,
no GOOGLE_API_KEY fallback) and surfaces HTTP, quota, timeout, auth, and schema
errors honestly without substituting fabricated outputs.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from typing import Any

import httpx

from models import (
    API_VERSION,
    ApiErrorDetail,
    DECISION_MODEL,
    DEFAULT_THINKING_LEVEL,
    REASONING_MODEL,
    VALID_THINKING_LEVELS,
)

DEFAULT_TIMEOUT_SECONDS = 60.0


class GeminiApiError(Exception):
    """Structured error surfaced directly as a degraded API response."""

    def __init__(
        self,
        *,
        code: str,
        http_status: int,
        message: str,
        upstream_status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.detail = ApiErrorDetail(
            code=code,
            http_status=http_status,
            upstream_status=upstream_status,
            message=message,
            retryable=retryable,
        )


def get_thinking_level() -> str:
    """Resolve NEON_THINKING_LEVEL from env, defaulting to 'low' for budget cap."""
    raw = os.environ.get("NEON_THINKING_LEVEL", DEFAULT_THINKING_LEVEL).strip().lower()
    if raw in VALID_THINKING_LEVELS:
        return raw
    return DEFAULT_THINKING_LEVEL


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise GeminiApiError(
            code="MISSING_API_KEY",
            http_status=503,
            message=(
                "GEMINI_API_KEY environment variable is not configured. "
                "Set it in Cloud Run or your local shell environment."
            ),
            retryable=False,
        )
    return key


def _default_client_factory(api_key: str, timeout_seconds: float) -> Any:
    """Build a google-genai Client targeting v1beta with GEMINI_API_KEY only."""
    try:
        from google import genai
    except ImportError as exc:
        raise GeminiApiError(
            code="MISSING_SDK",
            http_status=503,
            message="google-genai SDK is not installed in this Python environment.",
            retryable=False,
        ) from exc

    return genai.Client(
        api_key=api_key,
        http_options={
            "api_version": API_VERSION,
            "timeout": int(timeout_seconds * 1000),
        },
    )


def _attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_status_and_message(exc: Exception) -> tuple[int | None, str, str | None]:
    """Extract HTTP status code, message, and error status string from SDK exceptions."""
    status_code: int | None = None
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
            status_code = val
            break

    err_status = getattr(exc, "status", None)
    err_status_str = str(err_status) if err_status else None

    msg = getattr(exc, "message", None)
    message = str(msg if msg else exc).strip()[:400]
    return status_code, message, err_status_str


def _map_exception(exc: Exception, api_name: str, timeout_seconds: float) -> GeminiApiError:
    if isinstance(exc, GeminiApiError):
        return exc

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return GeminiApiError(
            code="UPSTREAM_TIMEOUT",
            http_status=504,
            message=f"{api_name} timed out after {timeout_seconds:.0f}s.",
            retryable=True,
        )

    status_code, message, err_status = _extract_status_and_message(exc)
    upper_msg = f"{err_status or ''} {message}".upper()

    if status_code == 429 or "RESOURCE_EXHAUSTED" in upper_msg or "QUOTA" in upper_msg:
        return GeminiApiError(
            code="QUOTA_EXCEEDED",
            http_status=429,
            upstream_status=status_code or 429,
            message=f"{api_name} quota or rate limit exceeded: {message}",
            retryable=True,
        )
    if status_code in (401, 403):
        return GeminiApiError(
            code="AUTH_ERROR",
            http_status=status_code,
            upstream_status=status_code,
            message=f"{api_name} authentication/permission error ({status_code}): {message}",
            retryable=False,
        )
    if status_code == 404:
        return GeminiApiError(
            code="MODEL_NOT_FOUND",
            http_status=404,
            upstream_status=404,
            message=f"{api_name} model or endpoint not found: {message}",
            retryable=False,
        )
    if status_code is not None and status_code >= 400:
        return GeminiApiError(
            code="UPSTREAM_HTTP_ERROR",
            http_status=502,
            upstream_status=status_code,
            message=f"{api_name} returned HTTP {status_code}: {message}",
            retryable=status_code >= 500,
        )
    if isinstance(exc, httpx.RequestError) or "DEADLINE_EXCEEDED" in upper_msg:
        return GeminiApiError(
            code="UPSTREAM_TIMEOUT" if "DEADLINE_EXCEEDED" in upper_msg else "NETWORK_ERROR",
            http_status=504 if "DEADLINE_EXCEEDED" in upper_msg else 502,
            message=f"{api_name} request error: {message}",
            retryable=True,
        )
    return GeminiApiError(
        code="UPSTREAM_SDK_ERROR",
        http_status=502,
        message=f"{api_name} SDK error: {message}",
        retryable=True,
    )


def _extract_interaction_text(interaction: Any) -> str:
    """Extract text from google-genai Interaction response defensively."""
    output_text = _attr_or_key(interaction, "output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    steps = _attr_or_key(interaction, "steps")
    if isinstance(steps, list):
        chunks: list[str] = []
        for step in reversed(steps):
            step_type = _attr_or_key(step, "type") or _attr_or_key(step, "step_type")
            if step_type not in (None, "model_output", "output", "message"):
                continue
            content = _attr_or_key(step, "content")
            if isinstance(content, list):
                for part in content:
                    text = _attr_or_key(part, "text")
                    if isinstance(text, str) and text:
                        chunks.append(text)
            elif isinstance(content, str) and content:
                chunks.append(content)
            if chunks:
                return "\n".join(chunks)

    raise GeminiApiError(
        code="EMPTY_MODEL_OUTPUT",
        http_status=502,
        message="gemini-4-neon returned no text output in the interaction response.",
        retryable=True,
    )


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _parse_decision_answer(q_id: str, q_type: str, raw: Any) -> dict[str, Any]:
    """Validate and normalize a single Decisions API answer without fabricating defaults."""
    if raw is None:
        raise GeminiApiError(
            code="INVALID_DECISION_RESPONSE",
            http_status=502,
            message=f"gemini-decision-2 answer for '{q_id}' is missing.",
            retryable=True,
        )

    confidence = _as_float(_attr_or_key(raw, "confidence"))
    if confidence is None:
        raise GeminiApiError(
            code="INVALID_DECISION_RESPONSE",
            http_status=502,
            message=f"gemini-decision-2 answer for '{q_id}' is missing numeric confidence.",
            retryable=True,
        )

    probs_raw = _attr_or_key(raw, "probabilities")
    probabilities: dict[str, float] | None = None
    if isinstance(probs_raw, dict):
        probabilities = {
            str(k): round(float(v), 4)
            for k, v in probs_raw.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }

    legend_raw = _attr_or_key(raw, "legend")
    legend: dict[str, str] | None = None
    if isinstance(legend_raw, dict):
        legend = {str(k): str(v) for k, v in legend_raw.items()}

    if q_type == "noul":
        value = _as_float(_attr_or_key(raw, "noul"))
        if value is None:
            value = _as_float(_attr_or_key(raw, "probability"))
        if value is None:
            value = _as_float(_attr_or_key(raw, "value"))
        if value is None:
            raise GeminiApiError(
                code="INVALID_DECISION_RESPONSE",
                http_status=502,
                message=f"gemini-decision-2 noul answer for '{q_id}' missing probability value.",
                retryable=True,
            )
        return {
            "type": "noul",
            "value": round(value, 4),
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "legend": legend,
        }

    if q_type == "choice":
        selected = (
            _attr_or_key(raw, "choice")
            or _attr_or_key(raw, "selected")
            or _attr_or_key(raw, "value")
        )
        if not isinstance(selected, str) or not selected:
            raise GeminiApiError(
                code="INVALID_DECISION_RESPONSE",
                http_status=502,
                message=f"gemini-decision-2 choice answer for '{q_id}' missing selected option.",
                retryable=True,
            )
        return {
            "type": "choice",
            "value": selected,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "legend": legend,
        }

    if q_type == "score":
        score = _as_float(_attr_or_key(raw, "score"))
        if score is None:
            score = _as_float(_attr_or_key(raw, "value"))
        if score is None:
            raise GeminiApiError(
                code="INVALID_DECISION_RESPONSE",
                http_status=502,
                message=f"gemini-decision-2 score answer for '{q_id}' missing numeric score.",
                retryable=True,
            )
        return {
            "type": "score",
            "value": round(score, 4),
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "legend": legend,
        }

    raise GeminiApiError(
        code="INVALID_DECISION_QUESTION_TYPE",
        http_status=500,
        message=f"Unsupported decision question type '{q_type}' for '{q_id}'.",
        retryable=False,
    )


class GeminiClient:
    """Stateless client wrapping google-genai Interactions & Decisions (v1beta)."""

    def __init__(
        self,
        *,
        client_factory: Callable[[str, float], Any] | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._client_factory = client_factory or _default_client_factory
        self._timeout = timeout_seconds

    def _build_client(self) -> Any:
        api_key = _get_api_key()
        return self._client_factory(api_key, self._timeout)

    async def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        schema: dict[str, Any],
        thinking_level: str | None = None,
        model: str = REASONING_MODEL,
    ) -> dict[str, Any]:
        resolved_level = (
            thinking_level
            if thinking_level in VALID_THINKING_LEVELS
            else get_thinking_level()
        )
        api_name = f"Interactions API ({model})"
        client = self._build_client()

        def _invoke() -> Any:
            return client.interactions.create(
                model=model,
                input=prompt,
                system_instruction=system_instruction,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
                generation_config={
                    "thinking_level": resolved_level,
                },
                store=False,
            )

        try:
            interaction = await asyncio.to_thread(_invoke)
        except Exception as exc:
            raise _map_exception(exc, api_name, self._timeout) from exc

        raw_text = _extract_interaction_text(interaction)
        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise GeminiApiError(
                code="INVALID_MODEL_JSON",
                http_status=502,
                message=f"{model} did not return valid strict JSON: {exc.msg}",
                retryable=True,
            ) from exc
        if not isinstance(parsed, dict):
            raise GeminiApiError(
                code="INVALID_MODEL_JSON",
                http_status=502,
                message=f"{model} JSON output must be an object.",
                retryable=True,
            )
        return parsed

    async def decide(
        self,
        *,
        context_input: str,
        questions: dict[str, dict[str, Any]],
        model: str = DECISION_MODEL,
    ) -> dict[str, dict[str, Any]]:
        api_name = f"Decisions API ({model})"
        client = self._build_client()

        def _invoke() -> Any:
            return client.decisions.create(
                model=model,
                input=context_input,
                questions=questions,
            )

        try:
            result = await asyncio.to_thread(_invoke)
        except Exception as exc:
            raise _map_exception(exc, api_name, self._timeout) from exc

        answers = _attr_or_key(result, "answers")
        if not isinstance(answers, dict):
            raise GeminiApiError(
                code="INVALID_DECISION_RESPONSE",
                http_status=502,
                message=f"{model} response is missing the 'answers' object.",
                retryable=True,
            )

        normalized: dict[str, dict[str, Any]] = {}
        for q_id, q_def in questions.items():
            if q_id not in answers:
                raise GeminiApiError(
                    code="INVALID_DECISION_RESPONSE",
                    http_status=502,
                    message=f"{model} response omitted answer for '{q_id}'.",
                    retryable=True,
                )
            normalized[q_id] = _parse_decision_answer(q_id, q_def["type"], answers[q_id])
        return normalized
