"""Demo: run the full pipeline over example comments (mock LLM, no queue writes).

Run:  python scripts/demo_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import format_decision, moderate

EXAMPLES = [
    "thanks so much!",
    "I will kill you if you keep editing.",
    "you are a stupid idiot",
    "gay people deserve equal rights",
    "this is a good article about the history of the region",
    "you fucking bitch",
    "that religion is peaceful and should be respected",
    "kill yourself loser",
]


def main() -> None:
    for text in EXAMPLES:
        print("=" * 72)
        print(format_decision(moderate(text, enqueue=False)))


if __name__ == "__main__":
    main()
