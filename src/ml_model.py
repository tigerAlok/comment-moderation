"""Layer 2 — TF-IDF + Logistic Regression classifier.

Trained on comments the rules did NOT resolve. Produces a probability for every
class; the *confidence* (top probability) decides whether we trust the label or
escalate to the LLM.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from src.config import (
    ML_CONFIDENT_THRESHOLD,
    RANDOM_STATE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ml_pipeline.joblib"


def build_model() -> Pipeline:
    """Fresh, untrained TF-IDF + LogisticRegression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=TFIDF_NGRAM_RANGE,
                    min_df=TFIDF_MIN_DF,
                    max_features=TFIDF_MAX_FEATURES,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        # Rare toxic classes get more weight than their 90%-safe
                        # frequency would otherwise grant them.
                        class_weight="balanced",
                        solver="liblinear",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    )
                ),
            ),
        ]
    )


def train(texts, labels) -> Pipeline:
    model = build_model()
    model.fit(texts, labels)
    return model


def predict_proba_frame(
    model: Pipeline,
    texts,
    threshold: float = ML_CONFIDENT_THRESHOLD,
) -> pd.DataFrame:
    """Return predicted label, confidence, and ambiguity flag for each text."""
    proba = model.predict_proba(texts)
    classes = np.asarray(model.named_steps["clf"].classes_)
    top_idx = proba.argmax(axis=1)
    rows = {
        "pred_label": classes[top_idx],
        "confidence": proba[np.arange(len(proba)), top_idx],
    }
    # Per-class probabilities (handy for the pipeline + comparison later).
    for j, cls in enumerate(classes):
        rows[f"p_{cls}"] = proba[:, j]
    out = pd.DataFrame(rows)
    out["ambiguous"] = out["confidence"] < threshold
    return out


def predict_one(model: Pipeline, text: str, threshold: float = ML_CONFIDENT_THRESHOLD) -> dict:
    frame = predict_proba_frame(model, [text], threshold=threshold)
    return frame.iloc[0].to_dict()


def save(model: Pipeline, path: Path | str = MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load(path: Path | str = MODEL_PATH) -> Pipeline:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run scripts/train_ml.py first.")
    return joblib.load(path)
