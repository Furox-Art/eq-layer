from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

from .textnorm import normalise_light as _normalise

SESSION_SCOPE_PATTERNS = (
    r"\bbundan sonra\b",
    r"\bbu sohbet(?:te| boyunca)\b",
    r"\bher zaman\b",
    r"\bdaima\b",
    r"\bfrom now on\b",
    r"\bfor this conversation\b",
    r"\bthroughout this conversation\b",
    r"\balways\b",
)

STRONG_TURKISH_STYLE_PATTERN = re.compile(
    r"\bbenimle\b.*\bkonuş\b",
    re.IGNORECASE,
)
STRONG_ENGLISH_STYLE_PATTERN = re.compile(
    r"\b(?:keep|make)\s+(?:your\s+)?responses?\b|\brespond\b.*\b(?:brief|concise|direct)\b",
    re.IGNORECASE,
)
_KEEP_RESPONSES_PATTERN = re.compile(
    r"\b(?:keep|make)\s+(?:your\s+)?responses?\b",
    re.IGNORECASE,
)


def _strong_style(text: str) -> bool:
    """Token-subsequence version of the strong-style patterns.

    The regex forms use ``.*`` between anchor words, which backtracks
    quadratically on repeated prefixes ("benimle " * n with no suffix).
    Per-line token scans are linear and keep the same word-boundary
    semantics (``\\w+`` tokens, same-line only, as with ``.*``).
    """
    for line in text.splitlines():
        tokens = re.findall(r"\w+", line.casefold())
        for anchor, targets in (
            ("benimle", ("konuş",)),
            ("respond", ("brief", "concise", "direct")),
        ):
            try:
                start = tokens.index(anchor)
            except ValueError:
                continue
            if any(target in tokens[start + 1:] for target in targets):
                return True
    return False


@dataclass(frozen=True)
class SessionPreferences:
    """Explicit session-scoped preferences, separate from affect.

    The state is recomputed from the visible transcript. It does not infer
    personality, emotional traits, or cross-session user properties.
    """

    verbosity: str | None = None
    directness: str | None = None
    no_guess: bool = False
    scope_limited: bool = False
    source_turns: tuple[int, ...] = ()
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


def _session_scoped(text: str) -> bool:
    low = _normalise(text)
    if any(re.search(pattern, low) for pattern in SESSION_SCOPE_PATTERNS):
        return True
    return bool(
        _strong_style(low) or _KEEP_RESPONSES_PATTERN.search(low)
    )


def _updates(text: str) -> dict:
    low = _normalise(text)
    updates: dict[str, object] = {}

    if re.search(r"\b(kısa|öz|brief|briefly|concise)\b", low):
        updates["verbosity"] = "low"
    if re.search(r"\b(detaylı|ayrıntılı|detailed)\b|\bin detail\b", low):
        updates["verbosity"] = "high"

    if re.search(r"\b(net|direkt|doğrudan|direct)\b|\bstraight to the point\b", low):
        updates["directness"] = "high"

    if "tahmin etme" in low or "uydurma" in low or "don't guess" in low or "do not guess" in low:
        updates["no_guess"] = True

    if (
        "sadece sorduğuma cevap ver" in low
        or "sadece istediğimi yap" in low
        or "only answer what i ask" in low
        or "only do what i ask" in low
        or "stay within scope" in low
    ):
        updates["scope_limited"] = True

    return updates


def infer_session_preferences(messages: list[dict]) -> SessionPreferences:
    """Infer only explicit, session-scoped style/control preferences.

    Later explicit session preferences override earlier conflicting values.
    Ordinary one-turn constraints are intentionally not persisted.
    """

    state = SessionPreferences()
    source_turns: list[int] = []
    evidence: list[str] = []

    for index, message in enumerate(messages):
        if message.get("role") != "user":
            continue

        text = str(message.get("content", "")).strip()
        if not text or not _session_scoped(text):
            continue

        updates = _updates(text)
        if not updates:
            continue

        state = replace(state, **updates)
        source_turns.append(index)
        for key, value in updates.items():
            evidence.append(f"turn:{index}:{key}={value}")

    return replace(
        state,
        source_turns=tuple(source_turns),
        evidence=tuple(evidence),
    )
