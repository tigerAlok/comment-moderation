"""Step 5 — run the LLM layer on the ambiguous comments + build a human queue.

Defaults to MOCK mode (no API key needed). Use --api to call DeepSeek for real
(requires DEEPSEEK_API_KEY and a small --limit to control cost).

Run:
  python scripts/run_llm_layer.py                 # mock, all ambiguous
  python scripts/run_llm_layer.py --api --limit 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

from src.config import (
    HIGH_RISK_LABELS,
    LLM_PRICE_INPUT_PER_1M,
    LLM_PRICE_OUTPUT_PER_1M,
    OUTPUTS,
    SINGLE_LABELS,
)
from src.human_queue import enqueue, summary
from src.llm_review import estimate_cost_usd, review_comment

PRED_PATH = OUTPUTS / "ml_test_predictions.csv"
RULES_UNRESOLVED_RATE = 0.9907  # share of all comments that reach Layer 2 (from Step 3)


def binary_toxic(y_true: pd.Series, y_pred: pd.Series) -> dict:
    true_pos = y_true != "safe"
    pred_pos = y_pred != "safe"
    tp = int((true_pos & pred_pos).sum())
    fp = int((~true_pos & pred_pos).sum())
    fn = int((true_pos & ~pred_pos).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "false_positives": fp, "false_negatives": fn}


def evaluate(y_true: pd.Series, y_pred: pd.Series, labels: list[str], name: str) -> dict:
    acc = float((y_true == y_pred).mean())
    macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    binm = binary_toxic(y_true, y_pred)
    print(f"  {name:<18} acc={acc:.4f}  macroF1={macro:.4f}  "
          f"toxicF1={binm['f1']:.4f}  FP={binm['false_positives']}  FN={binm['false_negatives']}")
    return {"accuracy": round(acc, 4), "macro_f1": round(macro, 4), "binary_toxic": binm}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--api", action="store_true", help="Use the real DeepSeek API")
    p.add_argument("--limit", type=int, default=0, help="Max comments to review (0 = all)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.api and not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit(
            "\n--api was requested but DEEPSEEK_API_KEY is not set.\n"
            "  1) Get a key: https://platform.deepseek.com/api_keys\n"
            "  2) Put it in .env (project root):  DEEPSEEK_API_KEY=your_key_here\n"
            "  3) Re-run, or omit --api to use the free MOCK mode.\n"
        )
    if not PRED_PATH.exists():
        raise SystemExit(f"Missing {PRED_PATH}. Run scripts/train_ml.py first.")

    df = pd.read_csv(PRED_PATH)
    amb = df[df["ambiguous"]].reset_index(drop=True)
    if args.limit:
        amb = amb.head(args.limit)

    mode = "REAL DeepSeek API" if args.api else "MOCK (no API calls, no cost)"
    print("=" * 72)
    print(f"LLM layer — mode: {mode}")
    print(f"Reviewing {len(amb):,} ambiguous comments "
          f"({len(amb) / len(df) * 100:.1f}% of Layer-2 workload)")
    print("=" * 72)

    rows = []
    for rec in amb.itertuples(index=False):
        res = review_comment(rec.comment_text, use_api=args.api)
        rows.append({
            "id": rec.id,
            "comment_text": rec.comment_text,
            "true_label": rec.label,
            "ml_label": rec.pred_label,
            "ml_confidence": rec.confidence,
            "llm_label": res["label"],
            "reason": res["reason"],
            "source": res["source"],
            "latency_ms": res["latency_ms"],
            "input_tokens": res["input_tokens"],
            "output_tokens": res["output_tokens"],
            "error": res["error"],
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS / "llm_reviews.csv", index=False)

    labels = [l for l in SINGLE_LABELS if l in set(out["true_label"]) | set(out["llm_label"])]

    print("\n[Quality on the ambiguous subset — ML vs LLM]")
    ml_metrics = evaluate(out["true_label"], out["ml_label"], labels, "ML on ambiguous")
    llm_metrics = evaluate(out["true_label"], out["llm_label"], labels, "LLM (final)")
    print(f"\n  labels changed by LLM: {int((out['ml_label'] != out['llm_label']).sum()):,} "
          f"of {len(out):,}")

    # --- Human review queue -------------------------------------------------
    # Safety net: anything EITHER the ML or the LLM considers high-risk must be
    # reviewed by a human before any penalty/ban.
    risky = out[
        out["llm_label"].isin(HIGH_RISK_LABELS) | out["ml_label"].isin(HIGH_RISK_LABELS)
    ].copy()
    risky["queue_label"] = np.where(
        risky["llm_label"].isin(HIGH_RISK_LABELS), risky["llm_label"], risky["ml_label"]
    )
    records = [
        {
            "id": r.id,
            "comment_text": r.comment_text,
            "predicted_label": r.queue_label,
            "confidence": r.ml_confidence,
            "source": r.source,
            "reason": r.reason,
        }
        for r in risky.itertuples(index=False)
    ]
    added = enqueue(records)
    print(f"\n[Human queue] enqueued {added} high-risk comments "
          f"(threat / severe_toxic / identity_attack).")
    print(f"  queue summary: {summary()}")

    # --- Cost estimate ------------------------------------------------------
    n = len(out)
    total_in = int(out["input_tokens"].sum())
    total_out = int(out["output_tokens"].sum())
    avg_in = total_in / n if n else 0
    avg_out = total_out / n if n else 0
    measured_cost = estimate_cost_usd(total_in, total_out)
    per_call = estimate_cost_usd(avg_in, avg_out)

    frac_ambiguous = len(amb) / len(df) if len(df) else 0
    hybrid_calls_10k = round(10_000 * RULES_UNRESOLVED_RATE * frac_ambiguous)
    cost_hybrid_10k = hybrid_calls_10k * per_call
    cost_llmonly_10k = 10_000 * per_call

    print("\n[Cost estimate — deepseek-flash PEAK prices, per 1M tokens: "
          f"in ${LLM_PRICE_INPUT_PER_1M} / out ${LLM_PRICE_OUTPUT_PER_1M}]")
    print(f"  avg tokens/call: in {avg_in:.0f}, out {avg_out:.0f}")
    print(f"  avg latency: {out['latency_ms'].mean():.1f} ms  (mock latency is not meaningful)")
    print(f"  measured cost for {n:,} reviewed comments: ${measured_cost:.4f}")
    print(f"  -> per 10,000 incoming comments:")
    print(f"       Hybrid  (ambiguous only): ~{hybrid_calls_10k:,} calls  ${cost_hybrid_10k:.2f}")
    print(f"       LLM-only (all comments) : 10,000 calls  ${cost_llmonly_10k:.2f}")
    if cost_llmonly_10k > 0:
        print(f"       Hybrid saves ~{(1 - cost_hybrid_10k / cost_llmonly_10k) * 100:.0f}% vs LLM-only")

    cost_summary = {
        "mode": "api" if args.api else "mock",
        "n_reviewed": n,
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "avg_latency_ms": round(float(out["latency_ms"].mean()), 2),
        "measured_cost_usd": round(measured_cost, 6),
        "frac_ambiguous_of_layer2": round(frac_ambiguous, 4),
        "hybrid_calls_per_10k": hybrid_calls_10k,
        "hybrid_cost_per_10k_usd": round(cost_hybrid_10k, 4),
        "llm_only_cost_per_10k_usd": round(cost_llmonly_10k, 4),
        "labels_changed_by_llm": int((out["ml_label"] != out["llm_label"]).sum()),
        "ml_on_ambiguous": ml_metrics,
        "llm_on_ambiguous": llm_metrics,
    }
    (OUTPUTS / "llm_cost.json").write_text(json.dumps(cost_summary, indent=2))
    print("\nSaved outputs/llm_reviews.csv and outputs/llm_cost.json")


if __name__ == "__main__":
    main()
