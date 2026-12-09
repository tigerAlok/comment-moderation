"""Layer 4 — human review queue.

Anything severe or ban-worthy (threat, severe_toxic, identity_attack) is written
to a CSV that a human moderator works through. Nothing is auto-banned.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import HIGH_RISK_LABELS, REVIEW_QUEUE

QUEUE_PATH = REVIEW_QUEUE / "human_queue.csv"
COLUMNS = [
    "id",
    "comment_text",
    "predicted_label",
    "confidence",
    "source",
    "reason",
    "risk_level",
    "status",
    "created_at",
]


def risk_level(label: str) -> str:
    if label in HIGH_RISK_LABELS:
        return "high"
    if label in {"toxic", "insult"}:
        return "medium"
    return "low"


def enqueue(records: list[dict], path: Path | str = QUEUE_PATH) -> int:
    """Append review records to the queue CSV (dedupes by `id`). Returns added count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    rows = []
    for rec in records:
        label = rec.get("predicted_label") or rec.get("label") or "unknown"
        rows.append(
            {
                "id": rec.get("id"),
                "comment_text": rec.get("comment_text", ""),
                "predicted_label": label,
                "confidence": rec.get("confidence"),
                "source": rec.get("source", ""),
                "reason": rec.get("reason", ""),
                "risk_level": risk_level(label),
                "status": "open",
                "created_at": now,
            }
        )

    new_df = pd.DataFrame(rows, columns=COLUMNS)
    if path.exists():
        old = pd.read_csv(path)
        combined = pd.concat([old, new_df], ignore_index=True)
        if combined["id"].notna().any():
            combined = combined.drop_duplicates(subset=["id"], keep="last")
        combined.to_csv(path, index=False)
    else:
        new_df.to_csv(path, index=False)

    return len(rows)


def load_queue(path: Path | str = QUEUE_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path)


def summary(path: Path | str = QUEUE_PATH) -> dict:
    df = load_queue(path)
    if df.empty:
        return {"total": 0}
    return {
        "total": int(len(df)),
        "by_label": df["predicted_label"].value_counts().to_dict(),
        "by_risk": df["risk_level"].value_counts().to_dict(),
        "open": int((df["status"] == "open").sum()),
    }
