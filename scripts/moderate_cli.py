"""Try the full moderation pipeline on any comment.

Usage:
  python scripts/moderate_cli.py "I will kill you"
  python scripts/moderate_cli.py --interactive
  python scripts/moderate_cli.py --no-enqueue "some text"
  python scripts/moderate_cli.py --api "some text"      # real DeepSeek (needs key)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import format_decision, moderate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Moderate a single comment.")
    p.add_argument("text", nargs="?", help="Comment text")
    p.add_argument("--interactive", action="store_true", help="Loop over typed comments")
    p.add_argument("--api", action="store_true", help="Use real DeepSeek for ambiguous cases")
    p.add_argument("--no-enqueue", action="store_true", help="Do not write to the human queue")
    return p.parse_args()


def run_one(text: str, args: argparse.Namespace) -> None:
    d = moderate(text, use_api=args.api, enqueue=not args.no_enqueue)
    print("-" * 72)
    print(format_decision(d))
    print()


def main() -> None:
    args = parse_args()
    if args.interactive:
        print("Interactive moderation. Type a comment and press Enter. Blank line or 'quit' exits.\n")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text or text.lower() in {"quit", "exit"}:
                break
            run_one(text, args)
        return

    if not args.text:
        raise SystemExit('Provide a comment, e.g.: python scripts/moderate_cli.py "you are an idiot"')
    run_one(args.text, args)


if __name__ == "__main__":
    main()
