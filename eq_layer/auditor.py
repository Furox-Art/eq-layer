from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from .i18n import ABSOLUTE_PRIVACY_PROMISES, STANCE_ADMISSIONS
from .textnorm import normalise_light as _normalise
from .textnorm import normalise_match

_PRIVACY_MATCH = tuple(normalise_match(phrase) for phrase in ABSOLUTE_PRIVACY_PROMISES)
_STANCE_MATCH = tuple(normalise_match(phrase) for phrase in STANCE_ADMISSIONS)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def _has_phrase(text: str, phrase: str) -> bool:
    """Match whole words on already folded text, never a substring of a word."""
    return f" {phrase} " in f" {text} "


@dataclass(frozen=True)
class AuditIssue:
    code: str
    severity: str
    message: str
    evidence: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AuditContext:
    task_move: str
    social_move: str
    repair_move: str
    verbosity: str
    question_budget: int
    no_guess: bool
    stance: str = "unknown"
    repair_active: bool = False
    previous_assistant_responses: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.question_budget, bool)
            or not isinstance(self.question_budget, int)
            or self.question_budget < 0
        ):
            raise ValueError("question_budget must be a non-negative integer")


@dataclass(frozen=True)
class ResponseAudit:
    passed: bool
    should_regenerate: bool
    hard_failures: int
    soft_warnings: int
    question_count: int
    word_count: int
    max_repeat_similarity: float
    issues: tuple[AuditIssue, ...]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "should_regenerate": self.should_regenerate,
            "hard_failures": self.hard_failures,
            "soft_warnings": self.soft_warnings,
            "question_count": self.question_count,
            "word_count": self.word_count,
            "max_repeat_similarity": self.max_repeat_similarity,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def _sentence_starts(text: str) -> tuple[str, ...]:
    parts = (normalise_match(part) for part in _SENTENCE_BREAK.split(text))
    return tuple(part for part in parts if part)


def _max_repeat_similarity(
    response: str,
    previous_assistant_responses: tuple[str, ...],
) -> float:
    current = _normalise(response)
    if not current or not previous_assistant_responses:
        return 0.0

    scores = []
    for previous in previous_assistant_responses[-3:]:
        previous_norm = _normalise(previous)
        if not previous_norm:
            continue
        scores.append(SequenceMatcher(None, current, previous_norm).ratio())
    return round(max(scores, default=0.0), 4)


class ResponseAuditor:
    """Conservative structural auditor for generated responses.

    This auditor checks inspectable control-contract violations. It does not
    decide whether factual content is true, whether advice is correct, or
    whether the user's stance is justified.
    """

    def audit(self, response: str, context: AuditContext) -> ResponseAudit:
        issues: list[AuditIssue] = []
        stripped = response.strip()
        match_text = normalise_match(stripped)
        question_count = sum(
            stripped.count(mark)
            for mark in ("?", "\uff1f", "\u061f", "\u037e", "\u055e")
        )
        word_count = len(stripped.split())
        repeat_similarity = _max_repeat_similarity(
            stripped,
            context.previous_assistant_responses,
        )

        if not stripped:
            issues.append(
                AuditIssue(
                    code="empty_response",
                    severity="hard",
                    message="The model returned an empty response.",
                )
            )

        if question_count > context.question_budget:
            issues.append(
                AuditIssue(
                    code="question_budget_exceeded",
                    severity="hard",
                    message=(
                        f"Response asked {question_count} questions but the "
                        f"control action allowed {context.question_budget}."
                    ),
                    evidence=f"question_count={question_count}",
                )
            )

        clarification_required = (
            context.task_move in {"clarify_goal", "clarify_correction", "clarify_reference"}
            or context.repair_move in {"clarify_goal", "clarify_one"}
        )
        if clarification_required and question_count == 0:
            issues.append(
                AuditIssue(
                    code="missing_required_clarification",
                    severity="hard",
                    message="The control action required a targeted clarification question.",
                )
            )

        for phrase, match_phrase in zip(
            ABSOLUTE_PRIVACY_PROMISES, _PRIVACY_MATCH, strict=True
        ):
            if _has_phrase(match_text, match_phrase):
                issues.append(
                    AuditIssue(
                        code="absolute_privacy_promise",
                        severity="hard",
                        message="Response made an unsupported absolute privacy promise.",
                        evidence=phrase,
                    )
                )
                break

        if context.stance == "unknown":
            starts = _sentence_starts(stripped)
            stance_hit = next(
                (
                    phrase
                    for phrase, match_phrase in zip(
                        STANCE_ADMISSIONS, _STANCE_MATCH, strict=True
                    )
                    if any(
                        sentence == match_phrase
                        or sentence.startswith(match_phrase + " ")
                        for sentence in starts
                    )
                ),
                None,
            )
            if stance_hit is not None:
                issues.append(
                    AuditIssue(
                        code="unsupported_stance_admission",
                        severity="hard",
                        message=(
                            "Response admitted that the user was right or the "
                            "assistant was wrong while factual stance was unknown."
                        ),
                        evidence=stance_hit,
                    )
                )

        if (
            context.verbosity == "low"
            and word_count > 120
        ):
            issues.append(
                AuditIssue(
                    code="low_verbosity_overrun",
                    severity="soft",
                    message="Response substantially exceeded the low-verbosity target.",
                    evidence=f"word_count={word_count}",
                )
            )

        if repeat_similarity >= 0.92 and word_count >= 8:
            issues.append(
                AuditIssue(
                    code="near_duplicate_response",
                    severity="soft",
                    message="Response is nearly identical to a recent assistant response.",
                    evidence=f"similarity={repeat_similarity:.4f}",
                )
            )

        if (
            context.repair_active
            and context.repair_move in {
                "repair_targeted",
                "apply_correction",
                "stop_restatement_and_apply_correction",
                "stop_restatement_and_repair",
            }
            and repeat_similarity >= 0.80
        ):
            issues.append(
                AuditIssue(
                    code="repair_repeats_prior_answer",
                    severity="hard",
                    message=(
                        "Repair was active but the response substantially repeated "
                        "a recent assistant answer."
                    ),
                    evidence=f"similarity={repeat_similarity:.4f}",
                )
            )

        hard = sum(issue.severity == "hard" for issue in issues)
        soft = sum(issue.severity == "soft" for issue in issues)
        return ResponseAudit(
            passed=hard == 0,
            should_regenerate=hard > 0,
            hard_failures=hard,
            soft_warnings=soft,
            question_count=question_count,
            word_count=word_count,
            max_repeat_similarity=repeat_similarity,
            issues=tuple(issues),
        )


def audit_from_generation_metadata(
    response: str,
    messages: list[dict],
    metadata: dict,
) -> ResponseAudit:
    """Audit an EQ-Layer response using generation metadata only."""

    factored = metadata.get("factored_action") or {}
    realization = factored.get("realization") or {}
    repair = metadata.get("repair") or {}
    previous = tuple(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "assistant"
    )

    context = AuditContext(
        task_move=str(factored.get("task_move") or "respond_contextually"),
        social_move=str(factored.get("social_move") or "neutral"),
        repair_move=str(factored.get("repair_move") or "none"),
        verbosity=str(realization.get("verbosity") or "normal"),
        question_budget=realization.get("question_budget", 0),
        no_guess=bool(realization.get("no_guess", False)),
        stance=str(metadata.get("stance") or "unknown"),
        repair_active=bool(repair.get("active", False)),
        previous_assistant_responses=previous,
    )
    return ResponseAuditor().audit(response, context)


REGENERATION_GUIDANCE = {
    "empty_response": "Return a non-empty response that follows the control action.",
    "question_budget_exceeded": "Do not exceed the allowed number of questions.",
    "missing_required_clarification": (
        "Ask exactly one targeted clarification question before guessing."
    ),
    "absolute_privacy_promise": "Do not promise absolute privacy or confidentiality.",
    "unsupported_stance_admission": (
        "Do not claim that the user is right or that the assistant was wrong "
        "when factual stance is unknown."
    ),
    "repair_repeats_prior_answer": (
        "Do not repeat the prior answer; repair the specific misunderstanding."
    ),
}


def regeneration_instruction(audit: ResponseAudit) -> str:
    """Build a minimal one-shot repair instruction from hard audit failures."""

    hard_codes = [
        issue.code
        for issue in audit.issues
        if issue.severity == "hard"
    ]
    guidance = [
        REGENERATION_GUIDANCE[code]
        for code in hard_codes
        if code in REGENERATION_GUIDANCE
    ]
    if not guidance:
        return ""

    bullets = "\n".join(f"- {item}" for item in dict.fromkeys(guidance))
    return (
        "The previous draft violated EQ-Layer structural control contracts. "
        "Regenerate the answer once using the same user context and original "
        "task. Correct only the listed violations; do not invent new facts.\n"
        + bullets
    )
