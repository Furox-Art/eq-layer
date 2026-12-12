"""Regression tests for boundary hardening (2026-12-09).

Confirmed escapes covered: deep-JSON RecursionError at the strict
ingress and in model-response decoding, unannotated UTF-8 decode
failures in JSONL loaders, trained-artifact load failures escaping
the CLI exit-2 mapping, lax secondary JSON loaders, determinism
compare robustness, non-increasing write_jsonl output, ballot/key
sequencing, import-time version fallback, and --repeats 0.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from eq_layer import _version
from eq_layer.affect import load_cases
from eq_layer.ab_eval import load_jsonl, write_jsonl
from eq_layer.json_contract import loads as strict_loads
from eq_layer.response_experiment import CommandModel
from eq_layer.trained_intent import load_jsonl_records

ROOT = Path(__file__).resolve().parents[1]
DEEP = "[" * 100000 + "]" * 100000


def _load_eval_module(name: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "eval" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_strict_loads_deep_is_value_error() -> None:
    with pytest.raises(ValueError):
        strict_loads(DEEP)


def test_cli_route_deep_messages_json_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    from eq_layer.cli import main

    with pytest.raises(SystemExit) as excinfo:
        main(["route", "--messages-json", DEEP])
    assert excinfo.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_decode_response_deep_json_falls_back_to_plain_text() -> None:
    assert CommandModel._decode_response(DEEP) == DEEP


def test_load_cases_invalid_utf8_is_annotated(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_bytes(b'{"id": 1}\n\xff\n')
    with pytest.raises(ValueError, match=re.escape(f"{path}:2:")):
        load_cases(str(path))


def test_ab_eval_load_jsonl_invalid_utf8_is_annotated(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"id": 1}\n\xff\n')
    with pytest.raises(ValueError, match=re.escape(f"{path}:2:")):
        load_jsonl(path)


def test_cli_missing_trained_artifact_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    from eq_layer.cli import main

    messages = '[{"role": "user", "content": "hello"}]'
    with pytest.raises(SystemExit) as excinfo:
        main(["route", "--messages-json", messages,
              "--affect-model", "missing-model.joblib"])
    assert excinfo.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_trained_intent_records_are_strict(tmp_path: Path) -> None:
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"text": "a", "text": "b", "label": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_jsonl_records(dup)
    nan_file = tmp_path / "nan.jsonl"
    nan_file.write_text('{"text": "a", "label": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_jsonl_records(nan_file)


def test_ab_score_key_duplicate_is_rejected(tmp_path: Path) -> None:
    ballot = tmp_path / "ballot.jsonl"
    ballot.write_text('{"id": "case-1"}\n', encoding="utf-8")
    key = tmp_path / "key.json"
    key.write_text(
        '{"case-1": {"A": "eq", "B": "base"},'
        ' "case-1": {"A": "base", "B": "eq"}}',
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "ab_score.py"),
         str(ballot), str(key)],
        capture_output=True, text=True, timeout=60, check=False, env=env,
    )
    assert result.returncode != 0
    assert "duplicate" in result.stderr


def test_determinism_compare_missing_files_is_usage_error(tmp_path: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "determinism_matrix.py"), "compare",
         str(tmp_path / "missing1.json"), str(tmp_path / "missing2.json")],
        capture_output=True, text=True, timeout=60, check=False, env=env,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_determinism_manifest_errors_tolerate_bad_shapes() -> None:
    engine = _load_eval_module("determinism_matrix")
    assert engine.manifest_errors([1, 2], "baseline")  # type: ignore[arg-type]
    errors = engine.manifest_errors(
        {"audit": "determinism-matrix", "schema_version": engine.SCHEMA_VERSION,
         "runs": [{"exit_code": 1}, "x"]},
        "baseline",
    )
    assert errors


def test_write_jsonl_rejects_nonfinite_and_preserves_existing(tmp_path: Path) -> None:
    target = tmp_path / "rows.jsonl"
    target.write_text("KEEP\n", encoding="utf-8")
    with pytest.raises(ValueError):
        write_jsonl(target, [{"x": float("nan")}])
    assert target.read_text(encoding="utf-8") == "KEEP\n"
    with pytest.raises(ValueError):
        write_jsonl(target, [{"text": "\ud800"}])
    assert target.read_text(encoding="utf-8") == "KEEP\n"


def test_version_fallback_on_unreadable_pyproject(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib.metadata import PackageNotFoundError

    def missing(_name):
        raise PackageNotFoundError("nope")

    monkeypatch.setattr(_version, "version", missing)
    real_read_text = Path.read_text

    def bad_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "pyproject.toml":
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")
        return real_read_text(self, *args, **kwargs)  # type: ignore[return-value]

    monkeypatch.setattr(Path, "read_text", bad_read_text)
    assert _version.detect_version() == "0.0.0+unknown"


def test_preferences_regex_is_not_quadratic() -> None:
    import time

    from eq_layer.preferences import infer_session_preferences

    started = time.perf_counter()
    result = infer_session_preferences(
        [{"role": "user", "content": "benimle " * 5000}]
    )
    assert time.perf_counter() - started < 2
    assert result.source_turns == ()
    scoped = infer_session_preferences(
        [{"role": "user", "content": "benimle kısa konuş"}]
    )
    assert scoped.verbosity == "low"


def test_interaction_quality_is_linear() -> None:
    import time

    from eq_layer.interaction import infer_interaction_quality

    messages = [{"role": "assistant", "content": "?"}] + [
        {"role": "user", "content": "i said x"} for _ in range(8000)
    ]
    started = time.perf_counter()
    infer_interaction_quality(messages)
    assert time.perf_counter() - started < 3


def test_binom_exact_recurrence_is_fast_and_exact() -> None:
    import time

    from eq_layer.ab_eval import _binom_two_sided_half, summarize

    assert _binom_two_sided_half(0, 2) == 0.5
    started = time.perf_counter()
    summary = summarize(4000, 4000, 0)
    assert time.perf_counter() - started < 2
    assert summary.exact_p_two_sided == 1.0


@pytest.mark.parametrize(
    "wins,losses,ties",
    [(True, False, False), (2.0, 1.0, 0), (-1, 2, 0), (5, -1, 0), (0, 0, -1)],
)
def test_summarize_domain_validation(wins, losses, ties) -> None:
    from eq_layer.ab_eval import summarize

    with pytest.raises(ValueError):
        summarize(wins, losses, ties)


def test_wilson_interval_rejects_nonfinite_z() -> None:
    from eq_layer.ab_eval import _wilson_interval

    with pytest.raises(ValueError, match="z"):
        _wilson_interval(1, 2, z=float("inf"))
    with pytest.raises(ValueError, match="z"):
        _wilson_interval(1, 2, z=float("nan"))


def test_intent_belief_huge_int_is_value_error() -> None:
    from eq_layer.intent_belief import IntentBelief, fuse_dialogue_evidence

    with pytest.raises(ValueError, match="finite"):
        IntentBelief.from_mapping({"question": 10**400})
    belief = IntentBelief.from_mapping({"statement": 1.0})
    with pytest.raises(ValueError, match="finite"):
        fuse_dialogue_evidence(belief, text="hi", act_confidence=10**400)  # type: ignore[arg-type]


def test_clamp_huge_int_is_value_error() -> None:
    from eq_layer.trained_affect import TrainedAffect

    clamp = TrainedAffect.__dict__["_clamp"]
    with pytest.raises(ValueError, match="finite"):
        clamp(10**400, 0, 1)  # type: ignore[operator]


def test_model_state_rejects_nonfinite_thresholds() -> None:
    from eq_layer.model_state import ModelStateError, validate_state

    for bad in (float("inf"), float("nan"), 10**400):
        with pytest.raises(ModelStateError, match="threshold"):
            validate_state(
                {"threshold": bad}, model="x",
                required={"threshold": (int, float)},
            )


def test_specificity_denominator_and_types() -> None:
    from eq_layer.steer import specificity_score

    assert specificity_score("cat", {"expected_concepts": ["cat", ""]}) == 1.0
    assert specificity_score("cat", {"expected_concepts": ["cat", "!!!"]}) == 1.0
    with pytest.raises(ValueError):
        specificity_score("cat", {"expected_concepts": "cat"})
    with pytest.raises(ValueError):
        specificity_score("cat", {"expected_concepts": [123]})


def test_auditor_counts_greek_and_armenian_questions() -> None:
    from eq_layer.auditor import AuditContext, ResponseAuditor

    context = AuditContext(
        task_move="respond", social_move="neutral", repair_move="none",
        verbosity="normal", question_budget=0, no_guess=False,
    )
    audit = ResponseAuditor().audit("α\u037e β\u055e", context)
    assert audit.question_count == 2
    assert any(issue.code == "question_budget_exceeded" for issue in audit.issues)


def test_count_sentences_handles_cjk_terminators() -> None:
    from eq_layer.response_experiment import count_sentences

    assert count_sentences("一。二？三！四。") == 4


def test_audit_from_metadata_budget_false_is_rejected() -> None:
    from eq_layer.auditor import audit_from_generation_metadata

    with pytest.raises(ValueError, match="question_budget"):
        audit_from_generation_metadata(
            "hello", [],
            {"factored_action": {"realization": {"question_budget": False}}},
        )


def test_generate_pairs_rejects_bool_regenerations() -> None:
    from types import SimpleNamespace

    from eq_layer.response_experiment import generate_pairs

    with pytest.raises(ValueError, match="auditor_regenerations"):
        generate_pairs(
            [], model=SimpleNamespace(), pipeline=SimpleNamespace(),  # type: ignore[arg-type]
            auditor_regenerations=True,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_limit", [True, float("inf"), 3.0])
def test_stratified_limit_must_be_exact_int(bad_limit) -> None:
    from eq_layer.response_experiment import select_stratified_cases

    cases = [{"source": {"stratum": "a"}}]
    with pytest.raises(ValueError, match="limit"):
        select_stratified_cases(cases, bad_limit)  # type: ignore[arg-type]


def test_dbdc3_turn_index_is_strict(tmp_path: Path) -> None:
    import zipfile as _zipfile

    from eq_layer.dbdc3 import parse_english_turns

    def payload_with(index_expr: str) -> bytes:
        return (
            '{"turns": [{"speaker": "S", "utterance": "hi", '
            f'"turn-index": {index_expr}, '
            '"annotations": [{"breakdown": "O"}]}]}'
        ).encode()

    for expr in ("1.9", "true", '"12"', '"abc"', "Infinity", "NaN", "null"):
        archive_path = tmp_path / "dbdc3.zip"
        with _zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("x/dbdc3/en/dev/x.json", payload_with(expr))
        with pytest.raises(ValueError):
            parse_english_turns(archive_path.read_bytes())


def test_dialogue_reference_large_history_is_fast() -> None:
    import time

    from eq_layer.dialogue_reference import infer_dialogue_reference

    messages = [
        {"role": "user", "content": "hello there general discussion about ordinary things " * 3}
        for _ in range(8000)
    ]
    messages.append({"role": "assistant", "content": "I can help with that."})
    messages.append({"role": "user", "content": "continue"})
    started = time.perf_counter()
    infer_dialogue_reference(messages)
    assert time.perf_counter() - started < 3


def test_dialogbank_legacy_fallback_is_not_quadratic() -> None:
    import time

    from eq_layer.dialogbank_iso import parse_diaml

    started = time.perf_counter()
    with pytest.raises(ValueError, match="no dialogue acts"):
        parse_diaml("<w>" * 16000, "http://example.invalid/x.diaml")
    assert time.perf_counter() - started < 3


def test_fetch_downloads_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request as _urlreq

    from eq_layer import coarse_discourse, dbdc3, dialogbank_iso

    class EndlessResponse:
        def read(self, size: int = -1) -> bytes:
            return b"x" * (size if size and size > 0 else 65536)

        def __enter__(self) -> EndlessResponse:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(
        _urlreq, "urlopen", lambda req, timeout=None: EndlessResponse()
    )
    monkeypatch.setattr(coarse_discourse, "_MAX_ARCHIVE_BYTES", 1024)
    with pytest.raises(ValueError, match="exceeds"):
        coarse_discourse.download_archive()
    monkeypatch.setattr(dbdc3, "_MAX_ARCHIVE_BYTES", 1024)
    with pytest.raises(ValueError, match="exceeds"):
        dbdc3.download_archive()
    monkeypatch.setattr(dialogbank_iso, "_MAX_TEXT_BYTES", 1024)
    with pytest.raises(ValueError, match="exceeds"):
        dialogbank_iso.fetch_text("http://example.invalid/x.diaml")


def test_coarse_load_examples_row_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io as _io
    import zipfile as _zipfile

    from eq_layer import coarse_discourse

    buffer = _io.BytesIO()
    with _zipfile.ZipFile(buffer, "w") as archive:
        rows = "".join(
            '{"id": %d, "text": "hi", "meta": {"majority_type": "x"}}\n' % i
            for i in range(20)
        )
        archive.writestr("data/utterances.jsonl", rows)
    monkeypatch.setattr(coarse_discourse, "_MAX_ROWS", 5)
    with pytest.raises(ValueError, match="exceeds"):
        coarse_discourse.load_examples(buffer.getvalue())


def test_cli_stdin_and_message_caps(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    import io as _io
    import json as _json

    from eq_layer import cli as eq_cli

    oversized = _json.dumps(
        [{"role": "user", "content": "x" * (17 * 1024 * 1024)}]
    )
    monkeypatch.setattr(
        sys, "stdin",
        type("FakeStdin", (), {"buffer": _io.BytesIO(oversized.encode())})(),
    )
    with pytest.raises(SystemExit) as excinfo:
        eq_cli.main(["route"])
    assert excinfo.value.code == 2

    many = _json.dumps([{"role": "user", "content": "hi"}] * 10001)
    with pytest.raises(ValueError, match="exceeds"):
        eq_cli._load_messages(many)
    long_content = _json.dumps(
        [{"role": "user", "content": "x" * 1_000_001}]
    )
    with pytest.raises(ValueError, match="exceeds"):
        eq_cli._load_messages(long_content)


def test_installer_symlink_escape_is_refused(tmp_path: Path) -> None:
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    try:
        (home / ".codex").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable on this platform")
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "install_agent_skills.py"),
         "--home", str(home), "--target", "codex", "--force"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert not (outside / "skills").exists()
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_ab_prepare_key_dir_fails_before_ballot(tmp_path: Path) -> None:
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        '{"id": "c1", "context": [], "baseline": "b", "eq": "e"}\n',
        encoding="utf-8",
    )
    ballot = tmp_path / "ballot.jsonl"
    key_dir = tmp_path / "keydir"
    key_dir.mkdir()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "ab_prepare.py"),
         str(pairs), str(ballot), str(key_dir)],
        capture_output=True, text=True, timeout=60, check=False, env=env,
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert not ballot.exists()


def test_determinism_out_alias_is_usage_error(tmp_path: Path) -> None:
    workload = tmp_path / "workload.py"
    workload.write_text("print('constant')\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "determinism_matrix.py"), "run",
         "--workload", str(workload), "--out", str(workload),
         "--seeds", "0", "--threads", "1"],
        capture_output=True, text=True, timeout=60, check=False, env=env,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
    assert workload.read_text(encoding="utf-8") == "print('constant')\n"


def test_reproducibility_persistent_timeout_is_bounded() -> None:
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location(
        "eq_repro_check", ROOT / "eval" / "reproducibility_check.py")
    assert spec is not None and spec.loader is not None
    module = _ilu.module_from_spec(spec)
    spec.loader.exec_module(module)
    import time as _time

    started = _time.perf_counter()
    with pytest.raises((TimeoutError, RuntimeError), match="timed out|timeout"):
        module.persistent_requests(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            {"model_id": "x"}, 1, timeout=1,
        )
    assert _time.perf_counter() - started < 10


def test_reproducibility_repeats_zero_is_usage_error() -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "reproducibility_check.py"),
         "--model-command", sys.executable + " -c pass", "--repeats", "0"],
        capture_output=True, text=True, timeout=60, check=False, env=env,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


# --- 100% branch-coverage completion for the bounded-execution paths -------

def test_fetch_download_file_bounded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import io as _io
    import urllib.request as _urlreq

    from eq_layer import _fetch

    def fake_open_factory(payload: bytes):
        def fake_open(request, timeout=None):
            return _io.BytesIO(payload)
        return fake_open

    dest = tmp_path / "out.bin"
    monkeypatch.setattr(_urlreq, "urlopen", fake_open_factory(b"payload!"))
    assert _fetch.download_file("https://example.invalid/x", dest, maximum=100) == 8
    assert dest.read_bytes() == b"payload!"

    monkeypatch.setattr(_urlreq, "urlopen", fake_open_factory(b"payload!"))
    with pytest.raises(ValueError, match="exceeds hard limit"):
        _fetch.download_file("https://example.invalid/x", dest, maximum=3)

    calls = {"n": 0}

    def fake_monotonic() -> float:
        calls["n"] += 1
        return 1000.0 if calls["n"] == 1 else 2000.0

    monkeypatch.setattr(_fetch.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(_urlreq, "urlopen", fake_open_factory(b"payload!"))
    with pytest.raises(ValueError, match="timed out"):
        _fetch.download_file("https://example.invalid/x", dest, timeout=5, maximum=100)

    calls["n"] = 0
    monkeypatch.setattr(_urlreq, "urlopen", fake_open_factory(b"payload!"))
    with pytest.raises(ValueError, match="timed out"):
        _fetch.fetch_bytes("https://example.invalid/x", timeout=5, maximum=100)


def test_cli_input_cap_all_branches(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    import io as _io

    from eq_layer import cli as eq_cli

    monkeypatch.setattr(eq_cli, "_MAX_INPUT_BYTES", 8)
    with pytest.raises(SystemExit) as excinfo:
        eq_cli.main(["route", "--messages-json", '[{"role":"user","content":"hi"}]'])
    assert excinfo.value.code == 2

    stdio_text = _io.StringIO("x" * 64)
    monkeypatch.setattr(sys, "stdin", stdio_text)
    with pytest.raises(SystemExit) as excinfo:
        eq_cli.main(["route"])
    assert excinfo.value.code == 2

    monkeypatch.setattr(eq_cli, "_MAX_INPUT_BYTES", 16 * 1024 * 1024)
    fake_stdin = type(
        "FakeStdin", (), {"buffer": _io.BytesIO(b'[{"role":"user","content":"hi"}]')}
    )()
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    assert eq_cli.main(["route"]) == 0
    assert '"policy"' in capsys.readouterr().out


def test_coarse_load_cap_and_row_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io as _io

    from eq_layer import coarse_discourse

    def archive_with(content: bytes) -> bytes:
        import zipfile as _zipfile

        buffer = _io.BytesIO()
        with _zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("data/utterances.jsonl", content)
        return buffer.getvalue()

    valid = b'{"id": 1, "text": "hi", "meta": {"majority_type": "x"}}\n'
    examples, _metadata = coarse_discourse.load_examples(archive_with(b"\n" + valid))
    assert len(examples) == 1

    monkeypatch.setattr(coarse_discourse, "_MAX_LINE_BYTES", 8)
    with pytest.raises(ValueError, match="line exceeds"):
        coarse_discourse.load_examples(archive_with(valid))
    monkeypatch.setattr(coarse_discourse, "_MAX_LINE_BYTES", 16 * 1024 * 1024)

    with pytest.raises(ValueError, match="invalid JSON row"):
        coarse_discourse.load_examples(archive_with(b"not json\n"))


def test_dbdc3_member_size_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import io as _io
    import zipfile as _zipfile

    from eq_layer import dbdc3

    buffer = _io.BytesIO()
    with _zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("pkg/dbdc3/en/dev/x.json", "[]")
        archive.writestr("pkg/dbdc3/en/dev/big.json", "[{}]")
    monkeypatch.setattr(dbdc3, "_MAX_MEMBER_BYTES", 3)
    with pytest.raises(ValueError, match="exceeds"):
        dbdc3.parse_english_turns(buffer.getvalue())


def test_interaction_and_reference_helper_branches() -> None:
    from eq_layer import dialogue_reference, interaction

    assert dialogue_reference._contains_phrase("please continue now", "continue") is True
    assert dialogue_reference._contains_phrase("please continue now", "absent") is False
    messages = [
        {"role": "system", "content": "context"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "what do you mean?"},
        {"role": "system", "content": "more context"},
        {"role": "user", "content": "I said: correct the value"},
    ]
    assert interaction._last_assistant_before(messages, 4) == 2
    state = interaction.infer_repair_state(messages)
    assert state is not None
    assert interaction._clarification_count(messages) == 1

    from eq_layer.trained_affect import TrainedAffect

    with pytest.raises(ValueError, match="finite number"):
        TrainedAffect._clamp(True, 0.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite number"):
        TrainedAffect._clamp(float("inf"), 0.0, 1.0)

    from eq_layer.ab_eval import _binom_two_sided_half

    with pytest.raises(ValueError, match="must be integers"):
        _binom_two_sided_half(True, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must lie within"):
        _binom_two_sided_half(5, 4)


def test_model_state_bool_and_intent_belief_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from eq_layer import intent_belief, policies
    from eq_layer.affect import AffectState
    from eq_layer.model_state import ModelStateError, _check

    assert intent_belief._is_finite_real(True) is False
    assert intent_belief._is_finite_real("x") is False

    belief = intent_belief.IntentBelief.from_mapping({"question": 1.0})
    object.__setattr__(
        belief,
        "probabilities",
        tuple((label, float("nan")) for label, _value in belief.probabilities),
    )
    with pytest.raises(ValueError, match="non-finite"):
        intent_belief.decide_intent_action(belief)

    with pytest.raises(ModelStateError, match="got bool"):
        _check("M", "field", True, (int,), None)

    selector = policies.Selector(default="missing-policy")
    monkeypatch.setattr(policies, "POLICIES", ())
    state = AffectState(
        valence=0, arousal=0, escalation_delta=0,
        stance="user_right", subtext="statement", turn_index=0,
    )
    with pytest.raises(ValueError, match="Unknown default policy"):
        selector.select(state)


def test_trained_intent_loader_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io as _io

    from eq_layer import trained_intent

    records_path = tmp_path / "records.jsonl"
    records_path.write_text('\n{"a": 1}\n\n{"b": 2}\n', encoding="utf-8")
    assert trained_intent.load_jsonl_records(records_path) == [{"a": 1}, {"b": 2}]

    records_path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON record"):
        trained_intent.load_jsonl_records(records_path)

    records_path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        trained_intent.load_jsonl_records(records_path)

    class FakeTraversable:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def joinpath(self, *parts: str) -> "FakeTraversable":
            return self

        def open(self, mode: str = "rb", encoding: str | None = None) -> _io.BytesIO:
            return _io.BytesIO(self._payload)

    def files_with(payload: bytes):
        return lambda _pkg: FakeTraversable(payload)

    monkeypatch.setattr(trained_intent.resources, "files", files_with(b'\n{"a": 1}\n'))
    assert trained_intent.bundled_training_records() == [{"a": 1}]
    monkeypatch.setattr(trained_intent.resources, "files", files_with(b"broken\n"))
    with pytest.raises(ValueError, match="invalid JSON record"):
        trained_intent.bundled_training_records()
    monkeypatch.setattr(trained_intent.resources, "files", files_with(b"[3]\n"))
    with pytest.raises(ValueError, match="must be an object"):
        trained_intent.bundled_training_records()


def test_trained_intent_load_training_examples_cap(tmp_path: Path) -> None:
    import joblib

    from eq_layer.model_state import ModelStateError
    from eq_layer.trained_intent import TrainedIntent

    path = tmp_path / "model.joblib"
    joblib.dump(
        {"model": 123, "confidence_threshold": 0.5, "training_examples": 10**10},
        path,
    )
    with pytest.raises(ModelStateError, match="training_examples"):
        TrainedIntent.load(path)


def test_response_experiment_real_capture_and_oversized_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eq_layer import response_experiment as experiment

    model = experiment.CommandModel(
        command=(
            sys.executable,
            "-c",
            "import json,sys; json.dump({'response':'real-ok'}, sys.stdout)",
        ),
        model_id="demo",
        timeout_seconds=15,
    )
    assert model.generate(
        [{"role": "user", "content": "hi"}], seed=1, condition="eq"
    ) == "real-ok"

    monkeypatch.setattr(experiment, "_MAX_RESPONSE_LINE_CHARS", 8)

    class FakeStdout:
        def readline(self, _size: int = -1) -> str:
            return "x" * 32

    reader_model = experiment.CommandModel(
        command=("demo-cli",), model_id="demo", timeout_seconds=5
    )
    process = type("P", (), {"stdout": FakeStdout()})()
    with pytest.raises(RuntimeError, match="exceeds the maximum line size"):
        reader_model._read_line(process, 5)  # type: ignore[arg-type]
