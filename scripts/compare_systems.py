"""Step 7 — compare three moderation systems on the SAME frozen test set.

   A) ML-only        : TF-IDF + LogisticRegression on every comment
   B) LLM-only       : send every comment to the LLM
   C) Hybrid         : Rules -> ML (confident) -> LLM (ambiguous only) -> human policy

Metrics: multi-class F1 (macro + weighted), binary-toxic FP/FN, LLM calls,
estimated API cost per 10,000 comments, and modeled latency.

Also logs IDENTITY-TERM FALSE POSITIVES (mentions an identity term, true label
is safe, but the system flagged it) separately for each system.

Run:  python scripts/compare_systems.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import (
    DATA_PROCESSED,
    IDENTITY_TERMS,
    LLM_ASSUMED_LATENCY_MS,
    ML_CONFIDENT_THRESHOLD,
    OUTPUTS,
    SINGLE_LABELS,
)
from src.llm_review import estimate_cost_usd, review_comment
from src.ml_model import load as load_model
from src.ml_model import predict_proba_frame
from src.rules import ALLOW, FLAG, apply_rules

TEST_PATH = DATA_PROCESSED / "test_split.csv"
_IDENTITY_RE = re.compile(r"\b(?:" + "|".join(map(re.escape, IDENTITY_TERMS)) + r")\b", re.I)


def identity_mask(texts) -> np.ndarray:
    return np.array([bool(_IDENTITY_RE.search(str(t))) for t in texts])


def binary_toxic(y_true, y_pred) -> dict:
    tp = int(((y_true != "safe") & (y_pred != "safe")).sum())
    fp = int(((y_true == "safe") & (y_pred != "safe")).sum())
    fn = int(((y_true != "safe") & (y_pred == "safe")).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "false_positives": fp, "false_negatives": fn, "tp": tp}


def metrics(y_true, y_pred, labels) -> dict:
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "binary": binary_toxic(y_true, y_pred),
    }


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    df = pd.read_csv(TEST_PATH)
    n = len(df)
    texts = df["comment_text"].tolist()
    true = df["label"].to_numpy()
    ids = df["id"].to_numpy()
    labels = [l for l in SINGLE_LABELS if l in set(true)]
    print(f"Frozen test set: {n:,} comments\n")

    model = load_model()

    # --- Pre-compute each layer's output once ---------------------------------
    t0 = time.perf_counter()
    rules = [apply_rules(t) for t in texts]
    t_rules = time.perf_counter() - t0

    t0 = time.perf_counter()
    ml = predict_proba_frame(model, texts, threshold=ML_CONFIDENT_THRESHOLD)
    t_ml = time.perf_counter() - t0
    ml_labels = ml["pred_label"].to_numpy()
    ml_conf = ml["confidence"].to_numpy()

    # LLM-only: review every comment (mock). Reused for the hybrid's ambiguous set.
    t0 = time.perf_counter()
    llm_labels = np.empty(n, dtype=object)
    llm_in = llm_out = 0
    for i, t in enumerate(texts):
        res = review_comment(t, use_api=False)
        llm_labels[i] = res["label"]
        llm_in += res["input_tokens"]
        llm_out += res["output_tokens"]
    t_llm_mock = time.perf_counter() - t0

    # --- Build the three predictions -----------------------------------------
    pred_a = ml_labels.copy()                       # A) ML-only

    pred_b = llm_labels.copy()                      # B) LLM-only

    pred_c = np.empty(n, dtype=object)             # C) Hybrid
    llm_calls_c = 0
    for i, r in enumerate(rules):
        if r.action == ALLOW:
            pred_c[i] = "safe"
        elif r.action == FLAG:
            pred_c[i] = r.label
        elif ml_conf[i] >= ML_CONFIDENT_THRESHOLD:
            pred_c[i] = ml_labels[i]
        else:
            pred_c[i] = llm_labels[i]
            llm_calls_c += 1

    # --- Metrics -------------------------------------------------------------
    systems = {
        "A) ML-only": (pred_a, 0),
        "B) LLM-only": (pred_b, n),
        "C) Hybrid": (pred_c, llm_calls_c),
    }
    results = {}
    for name, (pred, calls) in systems.items():
        results[name] = {**metrics(true, pred, labels), "llm_calls": calls}

    # --- Cost + latency modeling --------------------------------------------
    avg_in = llm_in / n
    avg_out = llm_out / n
    per_call = estimate_cost_usd(avg_in, avg_out)
    assumed_L = LLM_ASSUMED_LATENCY_MS

    for name, (pred, calls) in systems.items():
        calls_10k = calls * 10_000 / n
        results[name]["llm_calls_per_10k"] = round(calls_10k)
        results[name]["cost_per_10k_usd"] = round(calls_10k * per_call, 4)
        # modeled avg latency per comment (ms)
        compute_ms = (t_rules + t_ml) * 1000 / n  # rules+ml cost for hybrid-ish
        if name == "A) ML-only":
            avg_lat = t_ml * 1000 / n
        elif name == "B) LLM-only":
            avg_lat = (t_llm_mock * 1000 + n * assumed_L) / n
        else:
            avg_lat = compute_ms + (calls * assumed_L) / n
        results[name]["avg_latency_ms_modeled"] = round(avg_lat, 1)

    # --- Identity-term false positives (logged separately) -------------------
    ident = identity_mask(texts)
    fp_rows = []
    ident_fp_counts = {}
    for name, (pred, _calls) in systems.items():
        mask = ident & (true == "safe") & (pred != "safe")
        ident_fp_counts[name] = int(mask.sum())
        for i in np.where(mask)[0]:
            fp_rows.append({
                "system": name,
                "id": ids[i],
                "comment_text": texts[i],
                "true_label": true[i],
                "predicted_label": pred[i],
            })
    pd.DataFrame(fp_rows).to_csv(OUTPUTS / "identity_false_positives.csv", index=False)

    # --- Print comparison table ---------------------------------------------
    rows = []
    for name in systems:
        r = results[name]
        rows.append({
            "system": name,
            "macro_f1": round(r["macro_f1"], 4),
            "toxic_f1": round(r["binary"]["f1"], 4),
            "false_pos": r["binary"]["false_positives"],
            "false_neg": r["binary"]["false_negatives"],
            "llm_calls": r["llm_calls"],
            "llm_calls/10k": r["llm_calls_per_10k"],
            "cost_$10k": r["cost_per_10k_usd"],
            "latency_ms": r["avg_latency_ms_modeled"],
            "identity_fp": ident_fp_counts[name],
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS / "comparison_table.csv", index=False)

    print("=" * 110)
    print("THREE-SYSTEM COMPARISON (same frozen test set)")
    print("=" * 110)
    print(table.to_string(index=False))

    print(f"\nLLM token model: avg {avg_in:.0f} in / {avg_out:.0f} out per call; "
          f"cost/call ~${per_call:.6f}")
    print(f"Latency model assumes {assumed_L:.0f} ms per real LLM call (mock is ~0).")
    print(f"Measured mock wall time: rules {t_rules:.1f}s, ml {t_ml:.1f}s, llm-loop {t_llm_mock:.1f}s")

    print("\nIdentity-term false positives (benign mentions wrongly flagged):")
    for name, c in ident_fp_counts.items():
        print(f"  {name:<14} {c}")
    print(f"  -> full cases saved to outputs/identity_false_positives.csv")

    summary = {
        "n_test": n,
        "labels": labels,
        "threshold": ML_CONFIDENT_THRESHOLD,
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "per_call_cost_usd": round(per_call, 8),
        "assumed_llm_latency_ms": assumed_L,
        "measured_wall_s": {"rules": round(t_rules, 2), "ml": round(t_ml, 2),
                             "llm_mock": round(t_llm_mock, 2)},
        "systems": {name: {
            **_serialize(results[name]),
            "identity_false_positives": ident_fp_counts[name],
        } for name in systems},
    }
    (OUTPUTS / "comparison.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nSaved outputs/comparison_table.csv, comparison.json, identity_false_positives.csv")


def _serialize(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _serialize(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = round(float(v), 4)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


if __name__ == "__main__":
    main()
