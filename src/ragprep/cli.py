"""Command line entry points.

    python -m ragprep.cli build
    python -m ragprep.cli search "how long to file an appeal" --role member_services
    python -m ragprep.cli evaluate --min-recall 0.8
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .core import TfidfEmbedder, VectorIndex, build_chunks, evaluate

DOCS = Path("data/docs")
INDEX = Path("index")


def _index() -> tuple[VectorIndex, dict]:
    chunks, stats = build_chunks(DOCS, INDEX / "manifest.json")
    return VectorIndex(chunks, TfidfEmbedder()), stats


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="ragprep")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--role")
    s.add_argument("-k", type=int, default=3)
    e = sub.add_parser("evaluate")
    e.add_argument("--min-recall", type=float, default=0.0)
    a = p.parse_args(argv)

    idx, stats = _index()
    if a.cmd == "build":
        idx.save(INDEX)
        print(json.dumps(stats))
    elif a.cmd == "search":
        for chunk, score in idx.search(a.query, k=a.k, role=a.role):
            print(f"{score:.3f}  {chunk.chunk_id}\n       {chunk.text[:160]}")
    else:
        result = evaluate(idx, Path("eval/questions.jsonl"))
        print(json.dumps(result, indent=1))
        if result["recall@3"] < a.min_recall:
            logging.error("recall@3 %.3f below threshold %.3f", result["recall@3"], a.min_recall)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
