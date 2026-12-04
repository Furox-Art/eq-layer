"""Rater identity in eval/ab_score_multi.py is the path, never the basename.

Two raters may both name their file ballot.jsonl. Keying raters by basename
silently collapsed them, dropped a rater from the report and changed Fleiss'
kappa. The CLI must keep every distinct file and refuse a repeated one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eq_layer.ab_eval import DIMENSIONS

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "eval" / "ab_score_multi.py"


def _write_ballot(path: Path, vote: str) -> None:
    row = {"id": "case-1", "ratings": {dimension: vote for dimension in DIMENSIONS}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, list[Path]]:
    key = tmp_path / "key.json"
    key.write_text(
        json.dumps({"case-1": {"A": "eq", "B": "baseline"}}), encoding="utf-8"
    )
    ballots = [
        tmp_path / "alice" / "ballot.jsonl",
        tmp_path / "bob" / "ballot.jsonl",
        tmp_path / "carol" / "ratings.jsonl",
    ]
    _write_ballot(ballots[0], "A")
    _write_ballot(ballots[1], "A")
    _write_ballot(ballots[2], "B")
    return key, ballots


def test_duplicate_basenames_keep_every_rater(
    workspace: tuple[Path, list[Path]],
) -> None:
    key, ballots = workspace
    done = _run(str(key), *(str(path) for path in ballots))
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["n_raters"] == 3
    overall = report["dimensions"]["overall"]
    assert overall["case_majority_eq_wins"] == 1
    assert overall["fleiss_kappa"] == -0.5
    assert sorted(report["rater_reports"]) == sorted(
        os.path.normpath(str(path)) for path in ballots
    )


def test_distinct_filenames_give_the_same_result(
    workspace: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    key, ballots = workspace
    renamed = []
    for index, path in enumerate(ballots, start=1):
        target = tmp_path / f"rater{index}.jsonl"
        target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        renamed.append(target)
    done = _run(str(key), *(str(path) for path in renamed))
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["n_raters"] == 3
    assert report["dimensions"]["overall"]["fleiss_kappa"] == -0.5


def test_the_same_file_twice_is_refused(workspace: tuple[Path, list[Path]]) -> None:
    key, ballots = workspace
    done = _run(str(key), str(ballots[0]), str(ballots[0]))
    assert done.returncode == 2
    assert "must be distinct files" in done.stderr
    assert done.stdout == ""


def test_one_file_under_two_spellings_is_refused(
    workspace: tuple[Path, list[Path]],
) -> None:
    key, ballots = workspace
    first = ballots[0]
    alias = first.parent / ".." / first.parent.name / first.name
    done = _run(str(key), str(first), str(alias))
    assert done.returncode == 2
    assert "must be distinct files" in done.stderr


def test_a_single_ballot_is_still_refused(workspace: tuple[Path, list[Path]]) -> None:
    key, ballots = workspace
    done = _run(str(key), str(ballots[0]))
    assert done.returncode == 2
    assert "provide at least two rated ballots" in done.stderr
