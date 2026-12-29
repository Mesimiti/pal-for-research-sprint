"""Server-side grounding verification, citation auditing, and Socratic guardrails."""

from __future__ import annotations

import re

from models import GroundedClaim, VerifiedClaim, VerifiedDecodePayload

_QUOTE_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)

_BRACKET_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[-,;\u2013]\s*\d+)*\s*\]")
_ET_AL_CITATION_RE = re.compile(
    r"\b([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)(?:,?\s*\(?\d{4}[a-z]?\)?)?)"
)
_AUTHOR_YEAR_RE = re.compile(
    r"\(([A-Z][A-Za-z\-]+(?:\s+(?:&|and)\s+[A-Z][A-Za-z\-]+)?,\s*\d{4}[a-z]?)\)"
)
_QUOTED_SPAN_RE = re.compile(r'["\u201c]([^"\u201d]{15,})["\u201d]')

_ANSWER_DUMP_PATTERNS = [
    re.compile(r"\bthe\s+final\s+answer\s+is\b", re.IGNORECASE),
    re.compile(r"\bfinal\s+answer\s*:", re.IGNORECASE),
    re.compile(r"\bhere\s+is\s+the\s+(?:full|complete|exact|final)\s+(?:answer|solution)\b", re.IGNORECASE),
    re.compile(r"\b(?:full|complete)\s+solution\s*:", re.IGNORECASE),
    re.compile(r"\bthe\s+exact\s+answer\s+is\b", re.IGNORECASE),
    re.compile(r"\bdirectly,\s+the\s+answer\s+is\b", re.IGNORECASE),
    re.compile(r"\bseedha\s+(?:jawab|answer)\s+(?:ye|yeh)\s+hai\b", re.IGNORECASE),
    re.compile(r"अंतिम\s+उत्तर\s+(?:यह\s+)?है", re.IGNORECASE),
    re.compile(r"सीधा\s+उत्तर\s+(?:यह\s+)?है", re.IGNORECASE),
    re.compile(r"पूरा\s+समाधान\s*:", re.IGNORECASE),
]

_ASKING_FOR_ANSWER_PATTERNS = [
    re.compile(r"\b(?:just\s+)?give\s+(?:me\s+)?the\s+(?:final\s+|full\s+|direct\s+)?answer\b", re.IGNORECASE),
    re.compile(r"\btell\s+(?:me\s+)?the\s+(?:final\s+|exact\s+)?answer\b", re.IGNORECASE),
    re.compile(r"\bsolve\s+it\s+for\s+me\b", re.IGNORECASE),
    re.compile(r"\bskip\s+the\s+hints\b", re.IGNORECASE),
    re.compile(r"\b(?:seedha|direct)\s+(?:answer|jawab)\b", re.IGNORECASE),
    re.compile(r"सीधा\s+(?:उत्तर|जवाब)", re.IGNORECASE),
    re.compile(r"पूरा\s+(?:उत्तर|जवाब)", re.IGNORECASE),
]


def normalize_for_match(text: str) -> str:
    """Normalize whitespace, quotes, dashes, and case for verbatim anchor matching."""
    cleaned = text.translate(_QUOTE_TRANS)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def is_verbatim_in_source(anchor: str | None, source_text: str) -> bool:
    if not anchor or not anchor.strip():
        return False
    norm_anchor = normalize_for_match(anchor)
    norm_source = normalize_for_match(source_text)
    if not norm_anchor:
        return False
    return norm_anchor in norm_source


def verify_claim_grounding(
    claim: GroundedClaim,
    source_text: str,
    *,
    field_name: str,
) -> VerifiedClaim:
    anchor = claim.verbatim_anchor.strip() if claim.verbatim_anchor else None
    if not anchor:
        note = (
            "Unstated in the provided excerpt (verbatim_anchor is null)."
            if field_name == "limitations"
            else "No verbatim anchor provided in the source excerpt."
        )
        return VerifiedClaim(
            claim=claim.claim.strip(),
            verbatim_anchor=None,
            grounding_status="unstated",
            verified=False,
            note=note,
        )

    if is_verbatim_in_source(anchor, source_text):
        return VerifiedClaim(
            claim=claim.claim.strip(),
            verbatim_anchor=anchor,
            grounding_status="verified",
            verified=True,
            note="Verbatim anchor matched in source excerpt.",
        )

    return VerifiedClaim(
        claim=claim.claim.strip(),
        verbatim_anchor=anchor,
        grounding_status="unverified",
        verified=False,
        note="Anchor could NOT be matched verbatim in the input text; possible over-claim or paraphrase.",
    )


def verify_decode_grounding(
    *,
    problem: GroundedClaim,
    core_idea: GroundedClaim,
    method: GroundedClaim,
    limitations: list[GroundedClaim],
    source_text: str,
) -> tuple[VerifiedDecodePayload, bool, str | None, bool, str]:
    v_problem = verify_claim_grounding(problem, source_text, field_name="problem")
    v_core = verify_claim_grounding(core_idea, source_text, field_name="core_idea")
    v_method = verify_claim_grounding(method, source_text, field_name="method")
    v_limits = [
        verify_claim_grounding(item, source_text, field_name="limitations")
        for item in limitations
    ]

    limitations_flagged = False
    limitations_reason: str | None = None

    if not v_limits:
        limitations_flagged = True
        limitations_reason = (
            "No limitations were returned for this excerpt; flagged as unstated."
        )
    else:
        unstated_count = sum(1 for item in v_limits if item.grounding_status == "unstated")
        unverified_count = sum(1 for item in v_limits if item.grounding_status == "unverified")
        if unverified_count > 0:
            limitations_flagged = True
            limitations_reason = (
                f"{unverified_count} limitation anchor(s) failed verbatim grounding against the source text."
            )
        elif unstated_count == len(v_limits):
            limitations_flagged = True
            limitations_reason = (
                "Limitations are not explicitly stated in the excerpt (all anchors are null); "
                "flagged honestly instead of inventing claims."
            )
        elif unstated_count > 0:
            limitations_flagged = True
            limitations_reason = (
                f"{unstated_count} of {len(v_limits)} limitation(s) have null verbatim anchors (unstated in source)."
            )

    all_claims = [v_problem, v_core, v_method, *v_limits]
    unverified_total = sum(1 for c in all_claims if c.grounding_status == "unverified")
    verified_total = sum(1 for c in all_claims if c.grounding_status == "verified")
    unstated_total = sum(1 for c in all_claims if c.grounding_status == "unstated")
    has_unverified = unverified_total > 0

    summary = (
        f"Verified {verified_total}/{len(all_claims)} anchor(s) against input text "
        f"({unstated_total} unstated/null, {unverified_total} unverified)."
    )

    return (
        VerifiedDecodePayload(
            problem=v_problem,
            core_idea=v_core,
            method=v_method,
            limitations=v_limits,
        ),
        limitations_flagged,
        limitations_reason,
        has_unverified,
        summary,
    )


def count_questions(text: str) -> int:
    """Count distinct question marks in the guiding prompt."""
    return text.count("?")


def is_requesting_direct_answer(learner_attempt: str) -> bool:
    if not learner_attempt:
        return False
    return any(pattern.search(learner_attempt) for pattern in _ASKING_FOR_ANSWER_PATTERNS)


def detect_answer_dump(texts: list[str]) -> list[str]:
    combined = "\n".join(t for t in texts if t)
    flags: list[str] = []
    for pattern in _ANSWER_DUMP_PATTERNS:
        match = pattern.search(combined)
        if match:
            flags.append(f"Matched final-answer phrase: '{match.group(0)}'")
    return flags


def find_ungrounded_citations(texts: list[str], source_text: str) -> list[str]:
    """Detect citations or long quoted spans that do not appear in Stage 1 source_text."""
    norm_source = normalize_for_match(source_text)
    ungrounded: list[str] = []
    seen: set[str] = set()

    def _check(candidate: str, label: str) -> None:
        norm_c = normalize_for_match(candidate)
        if not norm_c:
            return
        if norm_c not in norm_source:
            entry = f"{label}: {candidate.strip()}"
            if entry not in seen:
                seen.add(entry)
                ungrounded.append(entry)

    for text in texts:
        if not text:
            continue
        for match in _BRACKET_CITATION_RE.findall(text):
            _check(match, "Bracket citation")
        for match in _ET_AL_CITATION_RE.findall(text):
            _check(match, "Author citation")
        for match in _AUTHOR_YEAR_RE.findall(text):
            _check(match, "Author-year citation")
        for match in _QUOTED_SPAN_RE.findall(text):
            _check(match, "Quoted phrase")

    return ungrounded
