"""Step 4 — train and evaluate the TF-IDF + Logistic Regression Layer 2.

Trains on comments the rules did NOT resolve, then evaluates:
  * "realistic" view: the rule-unresolved test comments (what Layer 2 actually sees)
  * "full test" view: all test comments (reference / ML-only baseline)

Also studies the confidence threshold: what fraction would escalate to the LLM,
and how much harder is the ambiguous subset.

Run:  python scripts/train_ml.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.config import (
    DATA_PROCESSED,
    HIGH_RISK_LABELS,
    ML_CONFIDENT_THRESHOLD,
    OUTPUTS,
    SINGLE_LABELS,
)
from src.data_loader import load_and_collapse, stratified_split
from src.ml_model import predict_proba_frame, save, train
from src.rules import UNRESOLVED, apply_rules

THRESHOLDS_TO_TEST = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]


def rule_action(text: str) -> str:
    return apply_rules(text).action


def binary_toxic(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Treat 'safe' as negative; everything else as positive (toxic)."""
    true_pos = y_true != "safe"
    pred_pos = y_pred != "safe"
    tp = int((true_pos & pred_pos).sum())
    fp = int((~true_pos & pred_pos).sum())
    fn = int((true_pos & ~pred_pos).sum())
    tn = int((~true_pos & ~pred_pos).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "true_negatives": tn,
    }


def plot_confusion(y_true, y_pred, labels, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", norm=matplotlib.colors.LogNorm())
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Layer 2 confusion matrix (rule-unresolved test)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def evaluate(name: str, y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> dict:
    macro = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    acc = float((y_true == y_pred).mean())
    print(f"\n--- {name} ({len(y_true):,} comments) ---")
    print(f"accuracy {acc:.4f} | macro-F1 {macro:.4f} | weighted-F1 {weighted:.4f}")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0, digits=3))
    return {
        "n": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(macro), 4),
        "weighted_f1": round(float(weighted), 4),
        "binary_toxic": binary_toxic(y_true, y_pred),
    }


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    df = load_and_collapse()
    train_df, test_df = stratified_split(df, test_size=0.2)
    print(f"Split: {len(train_df):,} train / {len(test_df):,} test")

    # Save the exact test split so later steps (LLM, comparison) reuse it.
    test_df.to_csv(DATA_PROCESSED / "test_split.csv", index=False)

    # Apply rules; Layer 2 trains on what the rules left unresolved.
    train_df = train_df.assign(action=train_df["comment_text"].map(rule_action))
    test_df = test_df.assign(action=test_df["comment_text"].map(rule_action))

    tr = train_df[train_df["action"] == UNRESOLVED]
    print(f"Training on {len(tr):,} rule-unresolved comments "
          f"({len(train_df) - len(tr):,} resolved by rules).")

    model = train(tr["comment_text"], tr["label"])
    model_path = save(model)
    print(f"Saved model -> {model_path}")

    # --- Evaluate on the realistic subset (rule-unresolved test) ------------
    te = test_df[test_df["action"] == UNRESOLVED].reset_index(drop=True)
    preds = predict_proba_frame(model, te["comment_text"], threshold=ML_CONFIDENT_THRESHOLD)

    labels_present = [l for l in SINGLE_LABELS if l in set(te["label"]) | set(preds["pred_label"])]
    metrics_realistic = evaluate("Realistic Layer 2 (rule-unresolved test)",
                                 te["label"], preds["pred_label"], labels_present)

    # --- Reference: all test comments (for ML-only baseline later) ----------
    all_preds = predict_proba_frame(model, test_df["comment_text"], threshold=ML_CONFIDENT_THRESHOLD)
    metrics_full = evaluate("Full test (reference / ML-only baseline)",
                            test_df["label"], all_preds["pred_label"], labels_present)

    plot_confusion(te["label"], preds["pred_label"], labels_present,
                   OUTPUTS / "ml_confusion_matrix.png")

    # --- Confidence-threshold study ----------------------------------------
    conf = preds["confidence"]
    print("\n[Confidence threshold study] (on rule-unresolved test)")
    print(f"  {'thr':>4}  {'ambig%':>7}  {'confident_acc':>13}  {'ambig_macroF1':>13}")
    threshold_rows = []
    for thr in THRESHOLDS_TO_TEST:
        amb = conf < thr
        conf_mask = ~amb
        conf_acc = float((te.loc[conf_mask, "label"] == preds.loc[conf_mask, "pred_label"]).mean()) if conf_mask.any() else float("nan")
        amb_f1 = (f1_score(te.loc[amb, "label"], preds.loc[amb, "pred_label"],
                           labels=labels_present, average="macro", zero_division=0) if amb.any() else float("nan"))
        print(f"  {thr:>4}  {amb.mean()*100:>6.1f}%  {conf_acc:>13.4f}  {amb_f1:>13.4f}")
        threshold_rows.append({
            "threshold": thr,
            "ambiguous_pct": round(float(amb.mean() * 100), 2),
            "confident_accuracy": round(conf_acc, 4),
            "ambiguous_macro_f1": round(float(amb_f1), 4),
        })

    selected = ML_CONFIDENT_THRESHOLD
    amb_sel = conf < selected
    print(f"\nSelected threshold = {selected}: "
          f"{amb_sel.mean()*100:.1f}% of Layer-2 comments escalate to the LLM.")

    # --- Persist predictions for later steps --------------------------------
    keep = test_df.loc[test_df["action"] == UNRESOLVED].reset_index(drop=True)
    merged = keep[["id", "comment_text", "label", "action"]].copy()
    merged["pred_label"] = preds["pred_label"].values
    merged["confidence"] = preds["confidence"].values
    merged["ambiguous"] = preds["ambiguous"].values
    for c in [c for c in preds.columns if c.startswith("p_")]:
        merged[c] = preds[c].values
    merged.to_csv(OUTPUTS / "ml_test_predictions.csv", index=False)

    summary = {
        "n_train_unresolved": int(len(tr)),
        "n_test_unresolved": int(len(te)),
        "labels_present": labels_present,
        "selected_threshold": selected,
        "realistic": metrics_realistic,
        "full_test": metrics_full,
        "threshold_study": threshold_rows,
        "ambiguous_pct_selected": round(float(amb_sel.mean() * 100), 2),
    }
    (OUTPUTS / "ml_metrics.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved outputs/ml_metrics.json and outputs/ml_test_predictions.csv")


if __name__ == "__main__":
    main()
