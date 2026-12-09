"""Project-wide configuration: paths, label taxonomy, and constants.

Keeping these in one place means every layer (rules, ML, LLM, pipeline)
agrees on the same labels, thresholds and file locations.
"""

from pathlib import Path

import os

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"
MODELS = PROJECT_ROOT / "models"
REVIEW_QUEUE = PROJECT_ROOT / "review_queue"
LOGS = PROJECT_ROOT / "logs"

TRAIN_CSV = DATA_RAW / "train.csv"

# --- Reproducibility -------------------------------------------------------
RANDOM_STATE = 42

# --- Labels ----------------------------------------------------------------
# Raw Jigsaw multi-label columns.
JIGSAW_LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

# How we collapse multi-label -> single label. Order = priority (worst wins).
# `obscene` is intentionally NOT mapped: it overlaps heavily with `toxic`
# and is not part of our product taxonomy.
LABEL_PRIORITY = [
    ("threat", "threat"),
    ("severe_toxic", "severe_toxic"),
    ("identity_hate", "identity_attack"),
    ("insult", "insult"),
    ("toxic", "toxic"),
]

# Full single-label taxonomy (display order = severity ascending).
SINGLE_LABELS = ["safe", "toxic", "insult", "threat", "identity_attack", "severe_toxic"]

# Labels that should never be auto-banned and always reach a human.
HIGH_RISK_LABELS = {"threat", "severe_toxic", "identity_attack"}

# --- Layer 2 (ML) ----------------------------------------------------------
# TF-IDF settings
TFIDF_MIN_DF = 2
TFIDF_MAX_FEATURES = 60_000
TFIDF_NGRAM_RANGE = (1, 2)

# Routing: ML is "confident" if its top-class probability reaches this.
# Below it -> ambiguous -> escalate to the LLM (Layer 3).
ML_CONFIDENT_THRESHOLD = 0.60

# --- Layer 3 (LLM) ---------------------------------------------------------
# NOTE: `deepseek-chat` was retired on 2026-07-24. The live model is
# `deepseek-flash` (DeepSeek-V4.1-Flash). Keep it configurable via .env.
LLM_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_TIMEOUT = float(os.getenv("DEEPSEEK_TIMEOUT", "30"))
LLM_MAX_RETRIES = int(os.getenv("DEEPSEEK_MAX_RETRIES", "2"))
# Assumed per-call latency (ms) for cost/time modeling, since mock mode is ~0.
LLM_ASSUMED_LATENCY_MS = float(os.getenv("DEEPSEEK_ASSUMED_LATENCY_MS", "1200"))

# USD per 1M tokens — deepseek-flash PEAK rates (Dec 2026). Off-peak is half.
LLM_PRICE_INPUT_PER_1M = float(os.getenv("DEEPSEEK_PRICE_INPUT", "0.30"))
LLM_PRICE_CACHED_INPUT_PER_1M = float(os.getenv("DEEPSEEK_PRICE_CACHED_INPUT", "0.006"))
LLM_PRICE_OUTPUT_PER_1M = float(os.getenv("DEEPSEEK_PRICE_OUTPUT", "1.20"))

# --- EDA helpers -----------------------------------------------------------
# Seed identity terms used to study false-positive risk. These are NOT a slur
# list — they are neutral group references that often appear in benign comments.
IDENTITY_TERMS = [
    "muslim",
    "islam",
    "jewish",
    "christian",
    "gay",
    "lesbian",
    "trans",
    "women",
    "woman",
    "black",
    "asian",
    "mexican",
    "immigrant",
    "disabled",
    "religion",
    "race",
    "gender",
]
