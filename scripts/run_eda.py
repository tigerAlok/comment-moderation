"""Step 2 — Exploratory Data Analysis for the Jigsaw toxic comments.

Answers, from the REAL data:
  1. How balanced are the classes (raw multi-label AND collapsed single-label)?
  2. How long are comments (overall and per label)?
  3. Which words are most associated with each toxic class?
  4. How often do neutral identity terms appear in BENIGN comments?
     (early warning about false positives)

Run:  python scripts/run_eda.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

# Make `src` importable when run as `python scripts/run_eda.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, don't try to open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import (
    IDENTITY_TERMS,
    JIGSAW_LABEL_COLUMNS,
    OUTPUTS,
    SINGLE_LABELS,
)
from src.data_loader import load_and_collapse

TOKEN_RE = re.compile(r"[a-z][a-z']+")
REPEATED_CHAR_RE = re.compile(r"(.)\1{3,}")  # e.g. "ahahahahaha", "sooooooo"
STOPWORDS = set(ENGLISH_STOP_WORDS)

MIN_POS_DF_FRACTION = 0.01   # a word must appear in >=1% of the class ...
MIN_POS_DF_FLOOR = 20        # ... but never require fewer than 20 comments
MIN_TOTAL_DF_FLOOR = 60      # and appear in at least this many comments overall
SMOOTHING_ALPHA = 0.5
TOP_N_WORDS = 15


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens: stopwords, garbled reps, and very long junk out."""
    tokens = []
    for word in TOKEN_RE.findall(text.lower()):
        if len(word) < 3 or len(word) > 20:
            continue
        if word in STOPWORDS or REPEATED_CHAR_RE.search(word):
            continue
        tokens.append(word)
    return tokens


def build_doc_freq(df: pd.DataFrame) -> tuple[dict[str, Counter], Counter]:
    """Document frequency (one count per comment per word) per label + overall.

    Document frequency is far more stable than raw token counts for spotting
    words *associated* with a class.
    """
    group = {label: Counter() for label in SINGLE_LABELS}
    total: Counter = Counter()
    for text, label in zip(df["comment_text"], df["label"]):
        toks = set(tokenize(text))  # set => count a word once per comment
        total.update(toks)
        group[label].update(toks)
    return group, total


def top_words_log_odds(
    pos: Counter,
    total: Counter,
    n_pos: int,
    n_neg: int,
) -> list[tuple[str, int, int, float]]:
    """Words most associated with a class, via smoothed log-odds of presence.

    A word only qualifies if it appears in enough comments of the class AND in
    enough comments overall, which removes rare typo/noise words that otherwise
    dominate raw log-odds.
    """
    neg = total - pos  # clamped at 0
    min_pos_df = max(MIN_POS_DF_FLOOR, int(MIN_POS_DF_FRACTION * n_pos))
    min_total_df = max(MIN_TOTAL_DF_FLOOR, 2 * min_pos_df)

    rows = []
    for word, c_pos in pos.items():
        c_neg = int(neg[word])
        c_total = c_pos + c_neg
        if c_pos < min_pos_df or c_total < min_total_df:
            continue
        p = (c_pos + SMOOTHING_ALPHA) / (n_pos + 2 * SMOOTHING_ALPHA)
        q = (c_neg + SMOOTHING_ALPHA) / (n_neg + 2 * SMOOTHING_ALPHA)
        score = float(np.log(p / (1 - p)) - np.log(q / (1 - q)))
        rows.append((word, c_pos, c_neg, score))

    rows.sort(key=lambda r: r[3], reverse=True)
    return rows[:TOP_N_WORDS]


def identity_term_analysis(df: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    """For each neutral identity term: how many mentions are actually benign?"""
    lowered = df["comment_text"].str.lower()
    rows = []
    for term in terms:
        mask = lowered.str.contains(rf"\b{re.escape(term)}\b", regex=True, na=False)
        n = int(mask.sum())
        if n == 0:
            continue
        labels = df.loc[mask, "label"]
        safe = int((labels == "safe").sum())
        rows.append(
            {
                "term": term,
                "mentions": n,
                "benign": safe,
                "benign_rate": round(safe / n, 3),
                "flagged": n - safe,
            }
        )
    return pd.DataFrame(rows).sort_values("mentions", ascending=False)


def plot_label_distribution(counts: pd.Series, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = counts.reindex(SINGLE_LABELS).fillna(0)
    bars = ax.bar(order.index, order.values, color="#4C72B0")
    ax.set_yscale("log")
    ax.set_ylabel("number of comments (log scale)")
    ax.set_title("Collapsed single-label distribution (log scale)")
    ax.bar_label(bars, fmt="%d", fontsize=8)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_comment_length(lengths: pd.Series, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(lengths, bins=60, color="#55A868")
    ax.set_xscale("log")
    ax.set_xlabel("comment length (characters, log scale)")
    ax.set_ylabel("number of comments")
    ax.set_title("Comment length distribution")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_length_by_label(df: pd.DataFrame, out_path: Path) -> None:
    medians = (
        df.assign(length=df["comment_text"].str.len())
        .groupby("label")["length"]
        .median()
        .reindex(SINGLE_LABELS)
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(medians.index, medians.values, color="#C44E52")
    ax.set_ylabel("median comment length (chars)")
    ax.set_title("Median comment length per label")
    ax.bar_label(bars, fmt="%.0f", fontsize=8)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    df = load_and_collapse()

    print("=" * 70)
    print(f"Dataset: {len(df):,} comments, {len(df.columns)} columns")
    print("=" * 70)

    # --- 1. Class balance ---------------------------------------------------
    print("\n[1] RAW multi-label prevalence (% of all comments):")
    for col in JIGSAW_LABEL_COLUMNS:
        n = int(df[col].sum())
        print(f"    {col:<14} {n:>7,}  ({n / len(df) * 100:5.2f}%)")

    collapsed = df["label"].value_counts().reindex(SINGLE_LABELS, fill_value=0)
    print("\n[1] COLLAPSED single-label distribution (worst-wins):")
    for label, n in collapsed.items():
        print(f"    {label:<16} {n:>7,}  ({n / len(df) * 100:5.2f}%)")

    collapsed.to_csv(OUTPUTS / "eda_label_distribution.csv", header=["count"])

    # --- 2. Comment length --------------------------------------------------
    lengths = df["comment_text"].str.len()
    print("\n[2] Comment length (characters):")
    print(
        f"    mean {lengths.mean():.0f} | median {lengths.median():.0f} | "
        f"p90 {lengths.quantile(0.90):.0f} | max {lengths.max():.0f}"
    )
    print(f"    comments <= 50 chars: {int((lengths <= 50).sum()):,} "
          f"({(lengths <= 50).mean() * 100:.1f}%)")

    plot_comment_length(lengths, OUTPUTS / "eda_comment_length.png")
    plot_length_by_label(df, OUTPUTS / "eda_length_by_label.png")

    # --- 3. Most toxic words (document-frequency log-odds) ------------------
    print("\n[3] Top words per toxic class (log-odds of presence, min support):")
    group, total = build_doc_freq(df)
    label_counts = df["label"].value_counts()
    word_rows = []
    for label in ["toxic", "insult", "threat", "identity_attack", "severe_toxic"]:
        n_pos = int(label_counts.get(label, 0))
        n_neg = len(df) - n_pos
        ranked = top_words_log_odds(group[label], total, n_pos, n_neg)
        for rank, (word, c_pos, c_neg, score) in enumerate(ranked, start=1):
            word_rows.append(
                {
                    "label": label,
                    "rank": rank,
                    "word": word,
                    "doc_freq_class": c_pos,
                    "doc_freq_rest": c_neg,
                    "log_odds": round(score, 3),
                }
            )
        print(f"    {label:<16}: " + ", ".join(w for w, *_ in ranked[:10]))

    pd.DataFrame(word_rows).to_csv(OUTPUTS / "eda_top_toxic_words.csv", index=False)

    # --- 4. Identity-term false-positive risk ------------------------------
    print("\n[4] Neutral identity terms - how often are their mentions BENIGN?")
    ident = identity_term_analysis(df, IDENTITY_TERMS)
    print(ident.to_string(index=False))
    ident.to_csv(OUTPUTS / "eda_identity_terms.csv", index=False)

    # --- Summary ------------------------------------------------------------
    summary = {
        "n_comments": int(len(df)),
        "label_counts": {k: int(v) for k, v in collapsed.items()},
        "label_pct": {k: round(v / len(df) * 100, 2) for k, v in collapsed.items()},
        "length_mean": float(lengths.mean()),
        "length_median": float(lengths.median()),
        "length_p90": float(lengths.quantile(0.90)),
        "length_max": int(lengths.max()),
        "pct_le_50_chars": round(float((lengths <= 50).mean() * 100), 2),
    }
    (OUTPUTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    # --- Plots --------------------------------------------------------------
    plot_label_distribution(collapsed, OUTPUTS / "eda_label_distribution.png")

    print("\nSaved artifacts to:", OUTPUTS)
    for name in [
        "eda_label_distribution.csv",
        "eda_label_distribution.png",
        "eda_comment_length.png",
        "eda_length_by_label.png",
        "eda_top_toxic_words.csv",
        "eda_identity_terms.csv",
        "eda_summary.json",
    ]:
        print("   -", name)


if __name__ == "__main__":
    main()
