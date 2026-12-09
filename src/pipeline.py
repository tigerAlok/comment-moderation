"""Step 6 — the full moderation pipeline.

Runs Layers 1 -> 2 -> 3 in order and applies the Layer-4 human-review policy.
Returns a rich, auditable decision object for a single comment.

Policy:
  allow         -> publish
  hide          -> auto-hide (reversible, no penalty)
  human_review  -> queue for a person (never auto-ban)

Anything high-risk (threat / severe_toxic / identity_attack) ALWAYS goes to a
human. If the LLM errors on an ambiguous comment, we escalate to a human rather
than guess.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from src.config import HIGH_RISK_LABELS, ML_CONFIDENT_THRESHOLD
from src.human_queue import enqueue as enqueue_human
from src.llm_review import estimate_cost_usd, review_comment
from src.ml_model import load as load_model
from src.ml_model import predict_one
from src.rules import ALLOW, FLAG, UNRESOLVED, apply_rules

# Actions
ALLOW_ACTION = "allow"
HIDE_ACTION = "hide"
HUMAN_ACTION = "human_review"

_MODEL = None


def _get_model():
    """Load the Layer-2 model once and cache it."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    return _MODEL


@dataclass
class ModerationDecision:
    comment: str
    label: str
    action: str
    layer: str
    confidence: float | None
    reason: str
    layers_ran: list[str] = field(default_factory=list)
    llm_called: bool = False
    llm_cost_usd: float = 0.0
    needs_human: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _decide_from_label(label: str) -> str:
    """Map a final label to an action (non-human cases)."""
    if label == "safe":
        return ALLOW_ACTION
    return HIDE_ACTION


def moderate(
    text: str,
    use_api: bool = False,
    enqueue: bool = True,
    model=None,
    threshold: float = ML_CONFIDENT_THRESHOLD,
) -> ModerationDecision:
    """Moderate ONE comment through all layers, in order."""
    started = time.perf_counter()
    layers: list[str] = []

    # --- Layer 1: rules -----------------------------------------------------
    r1 = apply_rules(text)
    layers.append("rules")

    if r1.action == ALLOW:
        return ModerationDecision(
            comment=text, label="safe", action=ALLOW_ACTION, layer="rules",
            confidence=1.0, reason=r1.reason, layers_ran=layers,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    if r1.action == FLAG:
        decision = ModerationDecision(
            comment=text, label=r1.label, action=HUMAN_ACTION, layer="rules",
            confidence=1.0, reason=r1.reason, layers_ran=layers,
            needs_human=True, latency_ms=(time.perf_counter() - started) * 1000,
        )
        if enqueue:
            _enqueue(decision)
        return decision

    # --- Layer 2: ML --------------------------------------------------------
    m = model if model is not None else _get_model()
    pred = predict_one(m, text, threshold=threshold)
    layers.append("ml")
    label = pred["pred_label"]
    confidence = float(pred["confidence"])

    if confidence >= threshold:
        if label in HIGH_RISK_LABELS:
            action = HUMAN_ACTION
        else:
            action = _decide_from_label(label)
        decision = ModerationDecision(
            comment=text, label=label, action=action, layer="ml",
            confidence=round(confidence, 4),
            reason=f"Layer-2 confident ({confidence:.2f})",
            layers_ran=layers, needs_human=action == HUMAN_ACTION,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        if enqueue and decision.needs_human:
            _enqueue(decision)
        return decision

    # --- Layer 3: LLM (ambiguous only) -------------------------------------
    res = review_comment(text, use_api=use_api)
    layers.append("llm")
    cost = estimate_cost_usd(res["input_tokens"], res["output_tokens"])

    if res["source"] == "error" or res["label"] is None:
        # Fail safe: don't guess on an uncertain comment.
        decision = ModerationDecision(
            comment=text, label=label, action=HUMAN_ACTION, layer="llm_fallback",
            confidence=round(confidence, 4),
            reason=f"LLM error, escalated: {res['error']}",
            layers_ran=layers, llm_called=True, llm_cost_usd=round(cost, 8),
            needs_human=True, latency_ms=(time.perf_counter() - started) * 1000,
        )
        if enqueue:
            _enqueue(decision)
        return decision

    final_label = res["label"]
    if final_label in HIGH_RISK_LABELS:
        action = HUMAN_ACTION
    else:
        action = _decide_from_label(final_label)

    decision = ModerationDecision(
        comment=text, label=final_label, action=action, layer="llm",
        confidence=round(confidence, 4),
        reason=f"LLM ({res['source']}): {res['reason']}",
        layers_ran=layers, llm_called=True, llm_cost_usd=round(cost, 8),
        needs_human=action == HUMAN_ACTION,
        latency_ms=(time.perf_counter() - started) * 1000,
    )
    if enqueue and decision.needs_human:
        _enqueue(decision)
    return decision


def _enqueue(decision: ModerationDecision) -> None:
    enqueue_human([
        {
            "id": None,
            "comment_text": decision.comment,
            "predicted_label": decision.label,
            "confidence": decision.confidence,
            "source": decision.layer,
            "reason": decision.reason,
        }
    ])


def format_decision(d: ModerationDecision) -> str:
    path = " -> ".join(d.layers_ran)
    lines = [
        f'Comment : {d.comment!r}',
        f'Label   : {d.label}',
        f'Action  : {d.action.upper()}',
        f'Layer   : {d.layer}  (path: {path})',
        f'Conf    : {d.confidence}',
        f'Reason  : {d.reason}',
        f'Human?  : {"YES -> queued" if d.needs_human else "no"}',
        f'LLM     : {"called" if d.llm_called else "not called"} '
        f'(cost ${d.llm_cost_usd:.6f})',
        f'Latency : {d.latency_ms:.1f} ms',
    ]
    return "\n".join(lines)
