#!/usr/bin/env python3
"""Run agent or baselines on a single message or golden set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spotify_agent.retrieve import ReplyRetriever

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def get_system(name: str, retriever: ReplyRetriever | None = None):
    # Argument parsing and help should not initialize the retrieval stack.
    from spotify_agent.agent import SupportAgent
    from spotify_agent.baselines import SimpleBaseline, TrivialBaseline
    from spotify_agent.retrieve import ReplyRetriever

    if name == "trivial":
        return TrivialBaseline()
    if name not in ("agent", "simple"):
        raise ValueError(name)
    if retriever is None:
        retriever = ReplyRetriever.load()
    return SupportAgent(retriever) if name == "agent" else SimpleBaseline(retriever)


def nonblank_text(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must contain non-whitespace characters")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["agent", "simple", "trivial"], default="agent")
    parser.add_argument("--text", required=True, type=nonblank_text)
    parser.add_argument("--exclude-id", default=None)
    args = parser.parse_args()

    system = get_system(args.system)
    exclude = [args.exclude_id] if args.exclude_id else None
    out = system.run(args.text, exclude_pair_ids=exclude)
    print(json.dumps(out.model_dump(), indent=2))


if __name__ == "__main__":
    main()
