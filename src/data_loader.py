"""Data loading + label collapse for the Jigsaw dataset.

Everything downstream (EDA, ML, pipeline) imports from here so the raw file is
only ever read and transformed in one place.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    JIGSAW_LABEL_COLUMNS,
    LABEL_PRIORITY,
    RANDOM_STATE,
    SINGLE_LABELS,
    TRAIN_CSV,
)


def load_train(path: Path | str | None = None) -> pd.DataFrame:
    """Load Jigsaw train.csv and validate the required columns."""
    path = Path(path) if path else TRAIN_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Training file not found: {path}\n"
            "Download the Jigsaw dataset (see DATA_SETUP.md) or point `path` at it."
        )

    df = pd.read_csv(path)

    required = {"comment_text", *JIGSAW_LABEL_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    return df


def collapse_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add a single `label` column from the multi-label flags (worst wins).

    Priority is defined by `LABEL_PRIORITY` (highest first). We apply the
    assignments in reverse so the highest-priority flag is written last and
    therefore wins.
    """
    label = pd.Series("safe", index=df.index, dtype=object)
    for column, name in reversed(LABEL_PRIORITY):
        label.loc[df[column] == 1] = name

    out = df.copy()
    out["label"] = label
    return out


def load_and_collapse(path: Path | str | None = None) -> pd.DataFrame:
    """Convenience: load Jigsaw and attach the single `label` column."""
    return collapse_labels(load_train(path))


def stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split on the collapsed `label` column."""
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


if __name__ == "__main__":
    data = load_and_collapse()
    print(f"Loaded {len(data):,} comments")
    print(data["label"].value_counts().reindex(SINGLE_LABELS, fill_value=0))
