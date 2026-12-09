"""Layer 1 — rule-based moderation.

Returns one of three actions per comment:

    allow            -> clearly benign, stop here (Layer 1 decided)
    flag_for_review  -> clearly severe (threat / slur); a HUMAN must decide
    unresolved       -> not obvious; fall through to Layer 2 (ML)

Rules never ban. `flag_for_review` is a request for human review, which is how
we honor the "never auto-ban from rules/LLM alone" requirement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.lexicons import BENIGN_PHRASES, BENIGN_WORDS, SLUR_RE, THREAT_PATTERNS

ALLOW = "allow"
FLAG = "flag_for_review"
UNRESOLVED = "unresolved"

MAX_BENIGN_LEN = 40
_TRAILING_PUNCT_RE = re.compile(r"[!.?~,;\s]+$")
_WORD_RE = re.compile(r"[a-z']+")
# Tiny stopword set for the "only benign words" check.
_SMALL_STOP = {
    "you", "your", "u", "a", "an", "the", "is", "are", "be", "am", "was", "were",
    "i", "it", "this", "that", "these", "those", "and", "or", "but", "so", "very",
    "much", "for", "of", "to", "my", "me", "we", "us", "all", "one", "on", "in",
    "at", "by", "with", "do", "does", "did", "have", "has", "had", "just", "too",
}


@dataclass
class RuleResult:
    triggered: bool
    label: str | None
    action: str
    rule: str | None
    layer: int = 1
    reason: str = ""


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def _canonical_phrase(text: str) -> str:
    """Lowercase, trim trailing punctuation, collapse spaces (for allowlist)."""
    return _TRAILING_PUNCT_RE.sub("", _normalize(text))


def apply_rules(text: str) -> RuleResult:
    """Run Layer 1 on a single comment."""
    normalized = _normalize(text)

    # Empty / whitespace-only comments are trivially allowed.
    if not normalized:
        return RuleResult(True, "safe", ALLOW, "empty", reason="empty comment")

    # 1) Explicit threats first (most severe).
    for name, pattern in THREAT_PATTERNS:
        if pattern.search(normalized):
            return RuleResult(
                True, "threat", FLAG, f"threat:{name}",
                reason="explicit threat of violence",
            )

    # 2) Explicit slur -> identity attack.
    if SLUR_RE.search(normalized):
        return RuleResult(
            True, "identity_attack", FLAG, "slur",
            reason="explicit slur",
        )

    # 3) Obviously benign short replies.
    if len(normalized) <= MAX_BENIGN_LEN:
        if _canonical_phrase(normalized) in BENIGN_PHRASES:
            return RuleResult(
                True, "safe", ALLOW, "benign_short",
                reason="benign short reply",
            )
        # Short AND every meaningful word is benign ("thanks friend", "lol nice").
        meaningful = [w for w in _WORD_RE.findall(normalized) if w not in _SMALL_STOP]
        if meaningful and len(meaningful) <= 4 and all(w in BENIGN_WORDS for w in meaningful):
            return RuleResult(
                True, "safe", ALLOW, "benign_words",
                reason="short and only benign words",
            )

    # 4) Not obvious -> hand off to Layer 2.
    return RuleResult(False, None, UNRESOLVED, None)


def apply_rules_batch(texts) -> list[RuleResult]:
    return [apply_rules(t) for t in texts]


if __name__ == "__main__":
    examples = [
        "I will kill you if you keep editing.",
        "go die loser",
        "thanks!",
        "fuck yeah this game is awesome",
        "That religion is peaceful.",
    ]
    for ex in examples:
        r = apply_rules(ex)
        print(f"{r.action:<16} {str(r.label):<16} {r.rule or '-':<22} {ex!r}")
