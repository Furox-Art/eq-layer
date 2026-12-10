"""Score multiple completed blinded A/B ballots.

Usage:
  python eval/ab_score_multi.py key.json rater1.jsonl rater2.jsonl rater3.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eq_layer.ab_eval import load_jsonl, score_multiple_blinded  # noqa: E402
from eq_layer.json_contract import loads as strict_json_loads  # noqa: E402


def same_ballot(first: str, second: str) -> bool:
    """Whether two arguments name the same file, so one rater is not counted twice."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return Path(first).resolve() == Path(second).resolve()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("rated_ballots", nargs="+")
    args = parser.parse_args()

    if len(args.rated_ballots) < 2:
        parser.error("provide at least two rated ballots")

    for index, path in enumerate(args.rated_ballots):
        for other in args.rated_ballots[index + 1:]:
            if same_ballot(path, other):
                parser.error(
                    f"rated ballots must be distinct files: {path!r} and {other!r} "
                    "are the same ballot"
                )

    with open(args.key, encoding="utf-8") as fh:
        key = strict_json_loads(fh.read())

    # The rater id is the path the operator passed, not the basename: two raters
    # may both name their file ballot.jsonl, and collapsing them would silently
    # drop a rater and change the reported agreement.
    ballots = {
        os.path.normpath(path): load_jsonl(path)
        for path in args.rated_ballots
    }
    report = score_multiple_blinded(ballots, key)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
