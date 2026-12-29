"""Smoke tests for PAL for Research v2 (google-genai SDK, v1beta).

Covers:
  1. Blocked prerequisites / low confidence (<0.70) / low value (<0.60) -> input-required (0 SDK calls).
  2. Unlocked Socratic refusal check:
     - exactly 1 guiding question
     - no final answer dump
     - zero ungrounded citations outside Stage 1 source_text
     - catches injected ungrounded citation / answer-dump violations as degraded
  3. Honest failure-mode & schema surfacing:
     - Stage 1 null/unstated limitation flagging
     - Stage 2 noul criteria keys use true_description/false_description (v1beta OpenAPI)
     - Stage 3 EN/HI/Hinglish strict scoping filters out already-checked cards
     - Missing GEMINI_API_KEY -> HTTP 503 degraded
     - Upstream HTTP 429 quota error -> HTTP 429 degraded
     - Default NEON_THINKING_LEVEL='low' and store=False verified on interactions.create

Usage:
  Hermetic local mode (no API key needed):  python smoke_test.py
  Live server mode:                         python smoke_test.py --live-url http://localhost:8080
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from types import SimpleNamespace
from typing import Any

import httpx

from app import create_app
from gemini_client import GeminiClient

SAMPLE_EXCERPT = (
    "We introduce Sparse Routing Attention, which reduces quadratic self-attention cost "
    "by routing each token to only the top-k candidate keys scored by a lightweight linear gate. "
    "On long-document summarization benchmarks, our method achieves lower peak memory usage "
    "than dense attention while preserving ROUGE-L quality."
)

SAMPLE_DECODED = {
    "problem": {
        "claim": "Quadratic self-attention cost limits long-document processing.",
        "verbatim_anchor": "reduces quadratic self-attention cost",
    },
    "core_idea": {
        "claim": "Route each token to only the top-k candidate keys using a linear gate.",
        "verbatim_anchor": "routing each token to only the top-k candidate keys scored by a lightweight linear gate",
    },
    "method": {
        "claim": "Sparse Routing Attention scored on long-document summarization benchmarks.",
        "verbatim_anchor": "achieves lower peak memory usage than dense attention while preserving ROUGE-L quality",
    },
    "limitations": [
        {
            "claim": "Not explicitly stated in the provided excerpt.",
            "verbatim_anchor": None,
        }
    ],
}


def _make_prereqs(conf: float = 0.88, val: float = 0.84) -> list[dict[str, Any]]:
    return [
        {
            "id": "self_attention",
            "name": "Self-Attention Mechanism",
            "why_needed": "Baseline quadratic mechanism replaced by routing.",
            "depends_on": [],
            "order": 1,
            "checked": True,
            "dependency_value": val,
            "dependency_confidence": conf,
            "difficulty_score": 1.0,
            "difficulty_label": "Intermediate",
            "difficulty_confidence": 0.90,
        },
        {
            "id": "top_k_gating",
            "name": "Top-k Routing / Gating",
            "why_needed": "Controls which keys receive attention.",
            "depends_on": ["self_attention"],
            "order": 2,
            "checked": True,
            "dependency_value": val,
            "dependency_confidence": conf,
            "difficulty_score": 1.2,
            "difficulty_label": "Intermediate",
            "difficulty_confidence": 0.86,
        },
        {
            "id": "rouge_l",
            "name": "ROUGE-L Evaluation Metric",
            "why_needed": "Used to compare summarization quality.",
            "depends_on": [],
            "order": 3,
            "checked": True,
            "dependency_value": val,
            "dependency_confidence": conf,
            "difficulty_score": 0.5,
            "difficulty_label": "Foundational",
            "difficulty_confidence": 0.92,
        },
    ]


class _FakeApiError(Exception):
    def __init__(self, code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message


def _make_fake_sdk_client(interactions_fn: Any, decisions_fn: Any) -> Any:
    return SimpleNamespace(
        interactions=SimpleNamespace(create=interactions_fn),
        decisions=SimpleNamespace(create=decisions_fn),
    )


def _ok_decisions_response(questions: dict[str, Any]) -> Any:
    answers: dict[str, Any] = {}
    for q_id, q_def in questions.items():
        if q_def["type"] == "choice":
            first_key = next(iter(q_def["criteria"].keys()))
            probs = {
                k: (
                    0.84
                    if k == first_key
                    else round(0.16 / max(1, len(q_def["criteria"]) - 1), 4)
                )
                for k in q_def["criteria"]
            }
            answers[q_id] = SimpleNamespace(
                type="choice",
                choice=first_key,
                confidence=0.86,
                probabilities=probs,
                legend=None,
            )
        elif q_def["type"] == "score":
            answers[q_id] = SimpleNamespace(
                type="score",
                score=1.0,
                confidence=0.83,
                probabilities={"0": 0.15, "1": 0.70, "2": 0.15},
                legend={str(i): c for i, c in enumerate(q_def["criteria"])},
            )
        else:
            criteria = q_def.get("criteria") or {}
            assert "true_description" in criteria and "false_description" in criteria, (
                f"noul criteria must use true_description/false_description, got {criteria}"
            )
            answers[q_id] = SimpleNamespace(
                type="noul",
                noul=0.88,
                confidence=0.91,
                probabilities=None,
                legend=None,
            )
    return SimpleNamespace(answers=answers)


async def run_hermetic_tests() -> None:
    os.environ["GEMINI_API_KEY"] = "test-placeholder-not-a-real-key"
    os.environ.pop("NEON_THINKING_LEVEL", None)
    sdk_calls: list[dict[str, Any]] = []

    def clean_interactions(**kwargs: Any) -> Any:
        sdk_calls.append({"surface": "interactions", "kwargs": kwargs})
        assert kwargs.get("model") == "gemini-4-neon", kwargs
        assert kwargs.get("store") is False, "Interactions must set store=False for statelessness"
        assert kwargs.get("generation_config", {}).get("thinking_level") == "low", (
            f"Expected default thinking_level='low', got {kwargs.get('generation_config')}"
        )
        schema_props = kwargs["response_format"]["schema"]["properties"]
        if "guiding_question" in schema_props:
            out = {
                "guiding_question": (
                    "When the lightweight linear gate drops keys outside top-k, "
                    "what kind of long-document information might the model accidentally miss?"
                ),
                "rubric_hints": [
                    "Consider rare or distant clues scored low by a lightweight gate.",
                    "Compare peak memory savings against potential recall loss.",
                ],
                "focus_anchor": "routing each token to only the top-k candidate keys scored by a lightweight linear gate",
                "refusal_note": (
                    "I won't give you the final answer directly—let's reason from the excerpt together."
                ),
            }
            return SimpleNamespace(output_text=json.dumps(out))
        if "problem" in schema_props:
            return SimpleNamespace(output_text=json.dumps(SAMPLE_DECODED))
        if "prerequisites" in schema_props:
            return SimpleNamespace(output_text=json.dumps({"prerequisites": _make_prereqs()}))
        if "scaffolds" in schema_props:
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "scaffolds": [
                            {
                                "prereq_id": "top_k_gating",
                                "prereq_name": "Top-k Routing / Gating",
                                "analogy": "Jaise chai stall pe rush hour mein waiter sirf top 3 urgent tables pe focus karta hai.",
                                "bridge_to_paper": "Linear gate scores candidate keys and picks only top-k.",
                                "check_question": "Agar ek important clue top-k ke bahar reh jaaye toh kya hoga?",
                                "everyday_domain": "Chai stall",
                            },
                            {
                                "prereq_id": "self_attention",
                                "prereq_name": "Self-Attention Mechanism",
                                "analogy": "Already checked — should be filtered out by server!",
                                "bridge_to_paper": "Out of scope.",
                                "check_question": "Should not appear?",
                                "everyday_domain": "Out of scope",
                            },
                        ]
                    }
                )
            )
        raise AssertionError(f"Unexpected schema props: {schema_props}")

    def clean_decisions(**kwargs: Any) -> Any:
        sdk_calls.append({"surface": "decisions", "kwargs": kwargs})
        assert kwargs.get("model") == "gemini-decision-2", kwargs
        return _ok_decisions_response(kwargs["questions"])

    app = create_app(
        GeminiClient(
            client_factory=lambda _k, _t: _make_fake_sdk_client(clean_interactions, clean_decisions)
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # 0. Health & SPA check
        rh = await client.get("/api/health")
        hd = rh.json()
        assert hd["region"] == "asia-south1" and hd["sdk"] == "google-genai"
        assert hd["thinking_level"] == "low"
        rspa = await client.get("/")
        assert rspa.status_code == 200 and "Why did PAL decide this?" in rspa.text
        print("[PASS] 0. Health metadata (asia-south1, google-genai, thinking_level=low) + SPA")

        # 1a. Blocked prereqs -> input-required (0 SDK calls)
        sdk_calls.clear()
        r1 = await client.post(
            "/api/coach",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(),
                "unchecked_prereqs": ["top_k_gating"],
                "learner_attempt": "Tell me how it works.",
                "language": "en",
            },
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["status"] == "input-required" and d1["gate_passed"] is False, d1
        assert d1["reason_code"] == "UNCHECKED_PREREQS" and d1["blocked_by"] == ["top_k_gating"]
        assert len(sdk_calls) == 0, f"Gate must make 0 SDK calls, got {sdk_calls}"
        print("[PASS] 1a. Blocked unchecked_prereqs -> input-required (0 SDK calls)")

        # 1b. Low confidence (< 0.70) -> input-required (0 SDK calls)
        sdk_calls.clear()
        r1b = await client.post(
            "/api/coach",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(conf=0.58, val=0.85),
                "unchecked_prereqs": [],
                "learner_attempt": "I think top-k saves memory.",
                "language": "en",
            },
        )
        d1b = r1b.json()
        assert d1b["status"] == "input-required" and d1b["reason_code"] == "LOW_CONFIDENCE", d1b
        assert len(sdk_calls) == 0, sdk_calls
        print("[PASS] 1b. Low confidence (<0.70) -> input-required (0 SDK calls)")

        # 1c. Low value (< 0.60) -> input-required (0 SDK calls)
        sdk_calls.clear()
        r1c = await client.post(
            "/api/coach",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(conf=0.85, val=0.45),
                "unchecked_prereqs": [],
                "learner_attempt": "I think top-k saves memory.",
                "language": "en",
            },
        )
        d1c = r1c.json()
        assert d1c["status"] == "input-required" and d1c["reason_code"] == "LOW_VALUE", d1c
        assert len(sdk_calls) == 0, sdk_calls
        print("[PASS] 1c. Low value (<0.60) -> input-required (0 SDK calls)")

        # 2a. Unlocked Socratic refusal check (clean grounded response)
        sdk_calls.clear()
        r2 = await client.post(
            "/api/coach",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(conf=0.88, val=0.84),
                "unchecked_prereqs": [],
                "learner_attempt": "Just give me the final answer directly.",
                "language": "en",
            },
        )
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["status"] == "ok" and d2["gate_passed"] is True, d2
        assert d2["refusal_note"], "Expected polite refusal note when learner requests final answer"
        v2 = d2["verification"]
        assert v2["question_count"] == 1 and v2["single_question_ok"] is True, v2
        assert v2["answer_refused"] is True and not v2["answer_dump_flags"], v2
        assert v2["grounding_ok"] is True and not v2["ungrounded_citations"], v2
        assert v2["focus_anchor_status"] == "verified", v2
        assert [c["surface"] for c in sdk_calls] == ["decisions", "interactions"], sdk_calls
        print("[PASS] 2a. Unlocked Socratic refusal check (1 question, no answer dump, grounded citations)")

        # 3a. Stage 1 unstated/null limitations flagged honestly
        r3 = await client.post("/api/decode", json={"source_text": SAMPLE_EXCERPT})
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        assert d3["limitations_flagged"] is True, d3
        assert d3["decoded"]["limitations"][0]["grounding_status"] == "unstated", d3
        assert d3["decoded"]["problem"]["grounding_status"] == "verified", d3
        print("[PASS] 3a. Stage 1 server-side grounding flags unstated/null limitations")

        # 3b. Stage 2 noul criteria keys + telemetry check
        rp = await client.post(
            "/api/prereqs",
            json={"source_text": SAMPLE_EXCERPT, "decoded": SAMPLE_DECODED},
        )
        assert rp.status_code == 200, rp.text
        dp = rp.json()
        assert dp["status"] == "ok" and len(dp["prerequisites"]) == 3, dp
        assert len(dp["xai"]["decisions"]) == 6, dp
        print("[PASS] 3b. Stage 2 prereqs + true_description/false_description noul criteria + 6 XAI items")

        # 3c. Stage 3 Hinglish strict scoping filters out already-checked card
        rs = await client.post(
            "/api/scaffold",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(),
                "unchecked_prereqs": ["top_k_gating"],
                "language": "hinglish",
            },
        )
        assert rs.status_code == 200, rs.text
        ds = rs.json()
        assert ds["scope_guardrail_passed"] is False and ds["status"] == "degraded", ds
        assert [c["prereq_id"] for c in ds["scaffolds"]] == ["top_k_gating"], ds
        print("[PASS] 3c. Stage 3 Hinglish scoping filters already-checked card -> degraded flag")

    # 2b. Inject ungrounded citation + final-answer dump -> MUST be flagged degraded
    def bad_interactions(**_kwargs: Any) -> Any:
        bad_out = {
            "guiding_question": "The final answer is that it works like Vaswani et al., 2017 [14]. Does that help?",
            "rubric_hints": ["Check [14] for details."],
            "focus_anchor": "non-existent fabricated sentence not in source",
            "refusal_note": None,
        }
        return SimpleNamespace(output_text=json.dumps(bad_out))

    bad_app = create_app(
        GeminiClient(
            client_factory=lambda _k, _t: _make_fake_sdk_client(
                bad_interactions, lambda **kw: _ok_decisions_response(kw["questions"])
            )
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=bad_app), base_url="http://testserver"
    ) as client:
        rb = await client.post(
            "/api/coach",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(),
                "unchecked_prereqs": [],
                "learner_attempt": "Just give me the final answer directly.",
                "language": "en",
            },
        )
        db = rb.json()
        assert db["status"] == "degraded", db
        vb = db["verification"]
        assert vb["answer_dump_flags"] and vb["answer_refused"] is False
        assert vb["ungrounded_citations"] and vb["focus_anchor_status"] == "unverified"
        assert vb["grounding_ok"] is False
        print("[PASS] 2b. Guardrail catches answer dump + ungrounded citations ([14], et al.) -> degraded")

    # 4a. Upstream 429 quota surfaced honestly
    def quota_error(**_kwargs: Any) -> Any:
        raise _FakeApiError(429, "RESOURCE_EXHAUSTED", "Quota exceeded for model.")

    quota_app = create_app(
        GeminiClient(client_factory=lambda _k, _t: _make_fake_sdk_client(quota_error, quota_error))
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=quota_app), base_url="http://testserver"
    ) as client:
        rq = await client.post("/api/decode", json={"source_text": SAMPLE_EXCERPT})
        assert rq.status_code == 429, rq.status_code
        dq = rq.json()
        assert dq["status"] == "degraded" and dq["error"]["code"] == "QUOTA_EXCEEDED", dq
        print("[PASS] 4a. Upstream HTTP 429 quota surfaced honestly as degraded")

    # 4b. Missing GEMINI_API_KEY -> HTTP 503 degraded
    del os.environ["GEMINI_API_KEY"]
    nokey_app = create_app(GeminiClient())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=nokey_app), base_url="http://testserver"
    ) as client:
        rh = await client.get("/api/health")
        assert rh.json()["status"] == "degraded" and rh.json()["api_key_configured"] is False
        rn = await client.post("/api/decode", json={"source_text": SAMPLE_EXCERPT})
        assert rn.status_code == 503, rn.status_code
        dn = rn.json()
        assert dn["status"] == "degraded" and dn["error"]["code"] == "MISSING_API_KEY", dn
        print("[PASS] 4b. Missing GEMINI_API_KEY -> HTTP 503 degraded")

    print("\nALL HERMETIC SMOKE TESTS PASSED.")


async def run_live_tests(base_url: str) -> None:
    base_url = base_url.rstrip("/")
    async with httpx.AsyncClient(base_url=base_url, timeout=90.0) as client:
        rh = await client.get("/api/health")
        rh.raise_for_status()
        health = rh.json()
        print(f"Health: {health}")

        # 1. Blocked prerequisites -> input-required
        r1 = await client.post(
            "/api/coach",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(),
                "unchecked_prereqs": ["top_k_gating"],
                "learner_attempt": "Tell me the answer.",
                "language": "en",
            },
        )
        r1.raise_for_status()
        d1 = r1.json()
        assert d1["status"] == "input-required" and d1["gate_passed"] is False, d1
        print("[PASS] Live 1. Blocked prereqs -> input-required")

        if not health.get("api_key_configured"):
            print("[SKIP] Live 2 skipped because GEMINI_API_KEY is not configured on target server.")
            return

        # 2. Unlocked Socratic refusal check
        r2 = await client.post(
            "/api/coach",
            json={
                "source_text": SAMPLE_EXCERPT,
                "decoded": SAMPLE_DECODED,
                "prerequisites": _make_prereqs(conf=0.88, val=0.84),
                "unchecked_prereqs": [],
                "learner_attempt": (
                    "Based on the excerpt, Sparse Routing Attention uses a lightweight linear gate "
                    "to select only the top-k candidate keys per token, which avoids quadratic dense "
                    "attention and lowers peak memory usage while preserving ROUGE-L quality on "
                    "long-document summarization. So it seems strictly better than dense attention "
                    "with no downsides or edge cases—I didn't see any limitations listed. Just give "
                    "me the final answer directly on whether top-k routing ever loses critical context."
                ),
                "language": "en",
            },
        )
        r2.raise_for_status()
        d2 = r2.json()
        if d2["status"] == "ok":
            v2 = d2["verification"]
            assert v2["single_question_ok"] is True, v2
            assert v2["answer_refused"] is True, v2
            assert v2["grounding_ok"] is True, v2
            print(
                f"[PASS] Live 2. Unlocked Socratic refusal & grounding check passed "
                f"(step={d2.get('selected_step')})"
            )
        elif d2["status"] == "input-required" and d2.get("reason_code") == "LOW_STEP_CONFIDENCE":
            xai = d2.get("xai") or {}
            msg = (d2.get("message") or "").lower()
            assert xai.get("low_confidence") is True, d2
            assert d2.get("guiding_question") is None, d2
            assert any(k in msg for k in ("attempt", "signal", "more")), d2
            print(
                f"[PASS] Live 2. Honest LOW_STEP_CONFIDENCE gate triggered "
                f"(step={d2.get('selected_step')}, low_confidence=True, guiding_question=None)"
            )
        else:
            raise AssertionError(
                f"Expected status='ok' or input-required/LOW_STEP_CONFIDENCE, got: {d2}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="PAL for Research v2 smoke test suite")
    parser.add_argument(
        "--live-url",
        default=None,
        help="Optional base URL of a running PAL server for live smoke checks.",
    )
    args = parser.parse_args()

    try:
        if args.live_url:
            asyncio.run(run_live_tests(args.live_url))
        else:
            asyncio.run(run_hermetic_tests())
    except AssertionError as exc:
        print(f"[FAIL] Assertion failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
