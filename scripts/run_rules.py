"""Step 3 — evaluate the rule-based Layer 1 on the real data.

We care about THREE things:
  1. Coverage  : what % of comments does Layer 1 resolve (so we skip ML/LLM)?
  2. Precision : when it allows, is it truly safe? when it flags, is it truly severe?
  3. Identity false positives: flagged comments that mention an identity term
     but are actually benign (logged separately, as required).

Run:  python scripts/run_rules.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import HIGH_RISK_LABELS, IDENTITY_TERMS, OUTPUTS
from src.data_loader import load_and_collapse
from src.rules import ALLOW, FLAG, UNRESOLVED, apply_rules


def identity_mask(texts: pd.Series) -> pd.Series:
    pattern = r"\b(?:" + "|".join(map(re.escape, IDENTITY_TERMS)) + r")\b"
    return texts.str.lower().str.contains(pattern, regex=True, na=False)


def precision(mask_pred: pd.Series, mask_correct: pd.Series) -> float:
    n = int(mask_pred.sum())
    return round(float((mask_pred & mask_correct).sum()) / n, 4) if n else float("nan")


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    df = load_and_collapse()

    actions, pred_labels, rules = [], [], []
    for text in df["comment_text"]:
        r = apply_rules(text)
        actions.append(r.action)
        pred_labels.append(r.label)
        rules.append(r.rule)

    df = df.assign(
        action=actions,
        pred_label=pred_labels,
        rule=rules,
    )
    total = len(df)

    allow_m = df["action"] == ALLOW
    flag_m = df["action"] == FLAG
    unresolved_m = df["action"] == UNRESOLVED
    true_safe = df["label"] == "safe"
    true_toxic = ~true_safe
    true_high_risk = df["label"].isin(HIGH_RISK_LABELS)

    print("=" * 72)
    print(f"Layer 1 evaluation over {total:,} real comments")
    print("=" * 72)

    print("\n[Coverage]")
    print(f"  allow            : {int(allow_m.sum()):>7,}  ({allow_m.mean() * 100:5.2f}%)")
    print(f"  flag_for_review  : {int(flag_m.sum()):>7,}  ({flag_m.mean() * 100:5.2f}%)")
    print(f"  unresolved -> ML : {int(unresolved_m.sum()):>7,}  ({unresolved_m.mean() * 100:5.2f}%)")
    print(f"  RESOLVED by rules: {int((~unresolved_m).sum()):>7,}  "
          f"({(~unresolved_m).mean() * 100:5.2f}%)")

    print("\n[Precision of ALLOW]  (want ~1.0; anything else is a toxic comment we let through)")
    allow_prec = precision(allow_m, true_safe)
    allow_fp = allow_m & true_toxic
    print(f"  allow precision: {allow_prec:.4f}   ({int(allow_fp.sum())} toxic comments wrongly allowed)")

    print("\n[Precision of FLAG]")
    flag_any = precision(flag_m, true_toxic)
    flag_high = precision(flag_m, true_high_risk)
    flag_exact = precision(flag_m, df["label"] == df["pred_label"])
    print(f"  flagged comments that are toxic (any class): {flag_any:.4f}")
    print(f"  flagged comments that are high-risk       : {flag_high:.4f}")
    print(f"  flagged comments matching predicted label : {flag_exact:.4f}")

    print("\n[Per-rule breakdown]")
    rule_stats = (
        df[df["rule"].notna()]
        .groupby("rule")
        .agg(
            n=("rule", "size"),
            toxic=("label", lambda s: int((s != "safe").sum())),
        )
    )
    rule_stats["toxic_rate"] = (rule_stats["toxic"] / rule_stats["n"]).round(3)
    print(rule_stats.sort_values("n", ascending=False).to_string())

    # --- Identity-term false positives on FLAGGED comments ------------------
    ident = identity_mask(df["comment_text"])
    ident_fp = flag_m & ident & true_safe
    print("\n[Identity-term false positives]  (flagged + identity term + actually benign)")
    print(f"  {int(ident_fp.sum())} comments -> saved to outputs/rules_identity_fp.csv")
    df.loc[ident_fp, ["comment_text", "label", "pred_label", "rule"]].to_csv(
        OUTPUTS / "rules_identity_fp.csv", index=False
    )

    # --- Dangerous false negatives: toxic comments wrongly ALLOWED ----------
    if allow_fp.any():
        df.loc[allow_fp, ["comment_text", "label", "rule"]].to_csv(
            OUTPUTS / "rules_allowed_fp.csv", index=False
        )
        print(f"\n[!] {int(allow_fp.sum())} toxic comments were ALLOWED -> outputs/rules_allowed_fp.csv")

    # --- How many real threats did the rules catch? -------------------------
    true_threat = df["label"] == "threat"
    caught = int((true_threat & flag_m).sum())
    print("\n[Recall check]")
    print(f"  real 'threat' comments: {int(true_threat.sum()):,} | caught by rules: {caught:,} "
          f"({caught / max(int(true_threat.sum()), 1) * 100:.1f}%)")

    summary = {
        "n_comments": total,
        "coverage_pct": round(float((~unresolved_m).mean() * 100), 2),
        "allow_count": int(allow_m.sum()),
        "allow_precision": allow_prec,
        "allow_false_positives": int(allow_fp.sum()),
        "flag_count": int(flag_m.sum()),
        "flag_any_toxic_precision": flag_any,
        "flag_high_risk_precision": flag_high,
        "flag_exact_precision": flag_exact,
        "threat_recall_pct": round(caught / max(int(true_threat.sum()), 1) * 100, 2),
        "identity_false_positives": int(ident_fp.sum()),
    }
    (OUTPUTS / "rules_eval.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved outputs/rules_eval.json")


if __name__ == "__main__":
    main()
