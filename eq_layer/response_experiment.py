from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Callable, Iterable

from .auditor import audit_from_generation_metadata, regeneration_instruction
from .policies import Selector
from .steer import Steer
from .tracker import ConversationTracker
from .trained_affect import TrainedAffect
from .trained_intent import TrainedIntent
from .trained_subtext import TrainedSubtext

_MAX_CAPTURE_BYTES = 16 * 1024 * 1024
_MAX_RESPONSE_LINE_CHARS = 16 * 1024 * 1024

# FullEQPipeline.load re-reads and unpickles both joblib artifacts on every
# call; eval/library loops that steer many cases pay os.path + unpickle
# cost per case. Cache one pipeline per (resolved path, size, mtime) of
# both artifacts: rewriting an artifact changes size/mtime and misses.
_PIPELINE_CACHE: dict[tuple[tuple[str, int, int], tuple[str, int, int]], FullEQPipeline] = {}


def _pipeline_cache_key(path: str | Path) -> tuple[str, int, int]:
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return (str(resolved), stat.st_size, stat.st_mtime_ns)


def _read_tail(handle: BinaryIO) -> str:
    handle.seek(0, os.SEEK_END)
    size = handle.tell()
    handle.seek(max(0, size - _MAX_CAPTURE_BYTES))
    return handle.read(min(size, _MAX_CAPTURE_BYTES)).decode("utf-8", "replace")


def _run_capture_bounded(
    arguments: list[str], *, input_text: str, timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run a one-shot model command spooling output to temp files.

    ``capture_output=True`` would buffer an unbounded flood in memory
    inside the timeout window; spooling bounds RAM, and only a bounded
    tail is read back as text.
    """
    with tempfile.TemporaryFile(mode="w+b") as outlog, \
            tempfile.TemporaryFile(mode="w+b") as errlog:
        process = subprocess.Popen(
            arguments,
            stdin=subprocess.PIPE,
            stdout=outlog,
            stderr=errlog,
        )
        try:
            process.communicate(
                input=input_text.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise subprocess.TimeoutExpired(
                arguments, timeout,
                output=_read_tail(outlog), stderr=_read_tail(errlog)) from None
        return subprocess.CompletedProcess(
            arguments, process.returncode, _read_tail(outlog), _read_tail(errlog))


LEAKAGE_FIELDS = {
    "expected_policy",
    "expected_intent",
    "expected_concepts",
    "annotated",
}


class ModelCommandTimeout(RuntimeError):
    """A model command failed to answer within its configured timeout.

    Raised for both the one-shot and the persistent command modes so callers
    (including the A/B generation CLI) can catch one typed error instead of
    pattern-matching messages. Subclasses ``RuntimeError`` like the other
    model-command failures.
    """


def _force_kill(process: subprocess.Popen) -> None:
    """Best-effort hard kill of a wedged child so its pipes close.

    Used by the persistent-command timeout path and as the escalation step of
    ``CommandModel.close``. Terminate first, then kill if the child ignores
    it; both are no-ops when the process has already been reaped.
    """
    try:
        process.terminate()
    except OSError:
        # The child may already have been reaped by the OS.
        pass
    try:
        process.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        # Ignored the graceful signal; escalate to kill below.
        pass
    try:
        process.kill()
    except OSError:
        # The child exited between the timeout and the kill.
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        # Last-resort wait; nothing further can be done without a block.
        pass


def validate_experiment_cases(cases: list[dict], *, final: bool = False) -> dict:
    errors: list[str] = []
    seen: set[str] = set()
    role_counts = {"user": 0, "assistant": 0, "system": 0, "other": 0}

    for index, case in enumerate(cases, start=1):
        case_id = str(case.get("id", "")).strip()
        if not case_id:
            errors.append(f"line {index}: missing id")
            continue
        if case_id in seen:
            errors.append(f"{case_id}: duplicate id")
        seen.add(case_id)

        messages = case.get("transcript") or case.get("context")
        if not isinstance(messages, list) or not messages:
            errors.append(f"{case_id}: missing transcript/context")
            continue
        if not any(
            isinstance(message, dict) and message.get("role") == "user"
            for message in messages
        ):
            errors.append(f"{case_id}: transcript contains no user turn")

        for message in messages:
            if not isinstance(message, dict):
                errors.append(f"{case_id}: non-object message")
                continue
            role = str(message.get("role", ""))
            role_counts[role if role in role_counts else "other"] += 1
            if not str(message.get("content", "")).strip():
                errors.append(f"{case_id}: empty message content")

        if final:
            leaked = sorted(LEAKAGE_FIELDS.intersection(case))
            if leaked:
                errors.append(
                    f"{case_id}: final held-out case contains development/gold fields: "
                    + ", ".join(leaked)
                )

    if final and len(cases) < 120:
        errors.append(
            f"final run has {len(cases)} cases; protocol target is at least 120 "
            "total cases to make ~90+ non-ties plausible"
        )

    return {
        "n_cases": len(cases),
        "unique_ids": len(seen),
        "role_counts": role_counts,
        "final_mode": final,
        "errors": errors,
        "ok": not errors,
    }


def select_stratified_cases(cases: list[dict], limit: int) -> list[dict]:
    """Select a deterministic, approximately balanced pilot across source strata.

    Strata are read from case["source"]["stratum"]. Selection preserves the
    within-stratum source order and interleaves strata round-robin so a simple
    prefix cannot accidentally become single-domain.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("Stratified limit must be >= 1.")

    groups: dict[str, list[dict]] = {}
    for case in cases:
        source = case.get("source")
        stratum = source.get("stratum") if isinstance(source, dict) else None
        if not stratum:
            raise ValueError(
                "Stratified selection requires source.stratum on every case."
            )
        groups.setdefault(str(stratum), []).append(case)

    if not groups:
        raise ValueError("No strata available for stratified selection.")

    strata = sorted(groups)
    target = min(limit, len(cases))
    base = target // len(strata)
    remainder = target % len(strata)
    quotas = {
        stratum: base + (1 if index < remainder else 0)
        for index, stratum in enumerate(strata)
    }

    # If a stratum is too small, redistribute its unused quota deterministically.
    deficit = 0
    for stratum in strata:
        available = len(groups[stratum])
        if quotas[stratum] > available:
            deficit += quotas[stratum] - available
            quotas[stratum] = available

    # target <= len(cases), and quota sums to target. Therefore when a
    # deficit exists, at least one stratum has spare capacity; an exhausted
    # full pass is mathematically impossible for valid inputs.
    while deficit > 0:
        for stratum in strata:
            if quotas[stratum] < len(groups[stratum]):
                quotas[stratum] += 1
                deficit -= 1
                if deficit == 0:
                    break

    selected: list[dict] = []
    max_quota = max(quotas.values(), default=0)
    for index in range(max_quota):
        for stratum in strata:
            if index < quotas[stratum]:
                selected.append(groups[stratum][index])

    return selected[:target]


def stratum_counts(cases: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        source = case.get("source")
        stratum = source.get("stratum") if isinstance(source, dict) else None
        key = str(stratum) if stratum else "unstratified"
        counts[key] = counts.get(key, 0) + 1
    return counts

def stable_case_seed(global_seed: int, case_id: str) -> int:
    digest = hashlib.sha256(f"{global_seed}:{case_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big", signed=False)


# The experiment's own clock. Reproducibility is a property of the artifact, so
# the wall clock must never leak into a generated record: the default is a
# fixed epoch and callers who need a real timestamp inject their own clock.
DEFAULT_EXPERIMENT_CLOCK_EPOCH = 0.0


def _fixed_experiment_clock() -> float:
    """Default experiment clock: a constant, so runs differ only by content."""
    return DEFAULT_EXPERIMENT_CLOCK_EPOCH


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class CommandModel:
    """Provider-neutral model adapter.

    The configured command receives one JSON object on stdin and must write
    either plain response text or a JSON object containing `text`/`response`
    on stdout. The same command/model id is used for both experiment arms.
    """

    command: tuple[str, ...]
    model_id: str
    temperature: float = 0.0
    timeout_seconds: int = 120
    persistent: bool = False
    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_shell(
        cls,
        command: str,
        *,
        model_id: str,
        temperature: float = 0.0,
        timeout_seconds: int = 120,
        persistent: bool = False,
    ) -> "CommandModel":
        parsed = tuple(shlex.split(command))
        if not parsed:
            raise ValueError("Model command cannot be empty.")
        return cls(
            command=parsed,
            model_id=model_id,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            persistent=persistent,
        )

    def generate(
        self,
        messages: list[dict],
        *,
        seed: int,
        condition: str,
    ) -> str:
        payload = {
            "model_id": self.model_id,
            "seed": seed,
            "temperature": self.temperature,
            "messages": messages,
        }
        if self.persistent:
            raw = self._persistent_generate(payload)
        else:
            try:
                completed = _run_capture_bounded(
                    list(self.command),
                    input_text=json.dumps(payload, ensure_ascii=False),
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                raise ModelCommandTimeout(
                    f"Model command did not respond within "
                    f"{self.timeout_seconds} seconds: {' '.join(self.command)}"
                ) from exc
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Model command failed ({completed.returncode}): "
                    f"{completed.stderr.strip()}"
                )
            raw = completed.stdout.strip()

        return self._decode_response(raw)

    def _start_persistent_process(self) -> subprocess.Popen[str]:
        return subprocess.Popen(
            list(self.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _persistent_generate(self, payload: dict) -> str:
        # One restart is permitted after a timeout. The model is sampled at
        # temperature 0 with a fixed seed, so retrying the same payload cannot
        # change the recorded output, and a single wedged read (2026-10-27:
        # the full-120 run died after 41 minutes) must not discard the run.
        last_timeout: ModelCommandTimeout | None = None
        for _ in range(2):
            if self._process is None:
                self._process = self._start_persistent_process()

            process = self._process
            if process.stdin is None or process.stdout is None:
                raise RuntimeError("Persistent model command pipes are unavailable.")
            if process.poll() is not None:
                stderr = process.stderr.read().strip() if process.stderr else ""
                raise RuntimeError(
                    f"Persistent model command exited ({process.returncode}): {stderr}"
                )

            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
            try:
                raw = self._read_line(process, self.timeout_seconds)
            except ModelCommandTimeout as exc:
                # _read_line force-killed the child; drop it so the next
                # attempt starts a fresh process.
                self._process = None
                last_timeout = exc
                continue
            if not raw:
                stderr = process.stderr.read().strip() if process.stderr else ""
                raise RuntimeError(
                    "Persistent model command returned an empty response. "
                    f"stderr={stderr}"
                )
            return raw

        assert last_timeout is not None
        raise last_timeout

    def _read_line(self, process: subprocess.Popen, timeout_seconds: float) -> str:
        """Read one stdout line from the child under a wall-clock deadline.

        A blocking ``readline()`` on a pipe waits until the child writes a
        newline, and on Windows a blocked pipe read cannot be interrupted, so
        the read runs on a daemon reader thread that is joined with the
        configured timeout. On expiry the child is force-killed: its stdout
        closes, the blocked read unwinds with EOF, and a wedged model command
        can never stall the experiment synchronously.
        """
        stdout = process.stdout
        if stdout is None:
            raise RuntimeError("Persistent model command pipes are unavailable.")

        lines: list[str] = []
        oversized = False

        def _read() -> None:
            nonlocal oversized
            line = stdout.readline(_MAX_RESPONSE_LINE_CHARS + 1)
            if len(line) > _MAX_RESPONSE_LINE_CHARS and not line.endswith("\n"):
                oversized = True
                return
            lines.append(line)

        reader = threading.Thread(
            target=_read,
            name="eq-layer-model-reader",
            daemon=True,
        )
        reader.start()
        reader.join(timeout_seconds)
        if reader.is_alive():
            _force_kill(process)
            raise ModelCommandTimeout(
                f"Persistent model command produced no response within "
                f"{timeout_seconds} seconds: {' '.join(self.command)}"
            )
        if oversized:
            raise RuntimeError("Persistent model command response exceeds the maximum line size.")
        return lines[0].strip() if lines else ""

    @staticmethod
    def _decode_response(raw: str) -> str:
        if not raw.strip():
            raise RuntimeError("Model command returned an empty response.")

        try:
            decoded = json.loads(raw)
        except (json.JSONDecodeError, RecursionError):
            return raw

        if isinstance(decoded, dict):
            for key in ("text", "response"):
                value = decoded.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

        raise RuntimeError(
            "Model command JSON must contain a non-empty 'text' or 'response'."
        )

    def close(self) -> None:
        if self._process is None:
            return
        process = self._process
        self._process = None
        if process.stdin is not None:
            process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _force_kill(process)


@dataclass
class FullEQPipeline:
    tracker: ConversationTracker
    intent: TrainedIntent
    selector: Selector

    @classmethod
    def load(
        cls,
        affect_model: str | Path,
        subtext_model: str | Path,
    ) -> "FullEQPipeline":
        key = (_pipeline_cache_key(affect_model), _pipeline_cache_key(subtext_model))
        cached = _PIPELINE_CACHE.get(key)
        if cached is not None:
            return cached
        pipeline = cls(
            tracker=ConversationTracker(
                affect=TrainedAffect.load(affect_model),
                subtext=TrainedSubtext.load(subtext_model),
            ),
            intent=TrainedIntent.from_bundled(),
            selector=Selector(),
        )
        _PIPELINE_CACHE[key] = pipeline
        return pipeline

    def steer_messages(
        self,
        messages: list[dict],
        *,
        annotated: dict | None = None,
    ) -> tuple[list[dict], dict]:
        tracked = self.tracker.infer(
            messages,
            turn_index=len(messages),
            annotated=annotated or {},
        )
        raw_intent = self.intent.infer(messages)
        intent = self.intent.reconcile_with_dialogue_evidence(
            raw_intent,
            messages,
            tracked.subtext.signals,
        )
        selection = self.selector.select(tracked.state, intent)
        steer = Steer.build(
            selection.policy,
            intent,
            repair=tracked.repair,
            interaction_quality=tracked.interaction_quality,
            reference=tracked.reference,
        )
        instruction = steer.system_instruction()

        steered = [{"role": "system", "content": instruction}, *messages]
        metadata = {
            "policy": selection.policy.name,
            "factored_action": (
                steer.action.to_dict()
                if steer.action is not None
                else None
            ),
            "register": selection.policy.register.value,
            "intent_kind": intent.kind,
            "intent_confidence": intent.confidence,
            "intent_kind_raw": raw_intent.kind,
            "intent_belief_raw": (
                raw_intent.belief.as_dict()
                if raw_intent.belief is not None
                else None
            ),
            "intent_risk_decision_raw": (
                {
                    "action": raw_intent.risk_decision.action,
                    "selected_intent": raw_intent.risk_decision.selected_intent,
                    "expected_loss": raw_intent.risk_decision.expected_loss,
                    "losses": raw_intent.risk_decision.losses_dict(),
                    "rationale": raw_intent.risk_decision.rationale,
                }
                if raw_intent.risk_decision is not None
                else None
            ),
            "intent_belief": (
                intent.belief.as_dict()
                if intent.belief is not None
                else None
            ),
            "intent_belief_entropy": (
                intent.belief.normalized_entropy
                if intent.belief is not None
                else None
            ),
            "intent_risk_decision": (
                {
                    "action": intent.risk_decision.action,
                    "selected_intent": intent.risk_decision.selected_intent,
                    "expected_loss": intent.risk_decision.expected_loss,
                    "losses": intent.risk_decision.losses_dict(),
                    "rationale": intent.risk_decision.rationale,
                }
                if intent.risk_decision is not None
                else None
            ),
            "subtext": tracked.subtext.label,
            "subtext_evidence_level": tracked.subtext.evidence_level,
            "stance": tracked.stance.label,
            "stance_evidence_level": tracked.stance.evidence_level,
            "repair": {
                "active": tracked.repair.active,
                "kind": tracked.repair.kind,
                "target_turn_index": tracked.repair.target_turn_index,
                "target_excerpt": tracked.repair.target_excerpt,
                "correction_excerpt": tracked.repair.correction_excerpt,
                "replacement_excerpt": tracked.repair.replacement_excerpt,
                "replacement_explicit": tracked.repair.replacement_explicit,
                "repeated": tracked.repair.repeated,
                "recent_repair_count": tracked.repair.recent_repair_count,
                "confidence": tracked.repair.confidence,
                "evidence_level": tracked.repair.evidence_level,
                "evidence": list(tracked.repair.evidence),
            },
            "interaction_quality": {
                "current": tracked.interaction_quality.current,
                "delta": tracked.interaction_quality.delta,
                "repeated_failure_count": tracked.interaction_quality.repeated_failure_count,
                "unresolved_repair_count": tracked.interaction_quality.unresolved_repair_count,
                "clarification_count": tracked.interaction_quality.clarification_count,
                "evidence_level": tracked.interaction_quality.evidence_level,
                "evidence": list(tracked.interaction_quality.evidence),
            },
            "dialogue_reference": {
                "active": tracked.reference.active,
                "form": tracked.reference.form,
                "resolved": tracked.reference.resolved,
                "target_turn_index": tracked.reference.target_turn_index,
                "target_role": tracked.reference.target_role,
                "target_excerpt": tracked.reference.target_excerpt,
                "anchor_turn_index": tracked.reference.anchor_turn_index,
                "anchor_excerpt": tracked.reference.anchor_excerpt,
                "requires_clarification": tracked.reference.requires_clarification,
                "confidence": tracked.reference.confidence,
                "evidence_level": tracked.reference.evidence_level,
                "evidence": list(tracked.reference.evidence),
                "candidate_stack": [
                    {
                        "turn_index": candidate.turn_index,
                        "role": candidate.role,
                        "kind": candidate.kind,
                        "excerpt": candidate.excerpt,
                        "evidence": list(candidate.evidence),
                    }
                    for candidate in tracked.reference.candidate_stack
                ],
            },
            "selection_rationale": selection.rationale,
        }
        return steered, metadata


# Surface-form limits expressed without any policy content. Used to build the
# length-matched control arm: the model is asked for the same amount of text it
# is asked for in the EQ arm, but receives no affect, intent, task or repair
# decision. Without it, EQ-vs-baseline measures length as much as steering.
#
# Every profile is a positive target. An earlier set was phrased as negative
# constraints ("no preamble, no caveats, no summary, no restatement") and was
# measured on a 12-case Qwen2.5-0.5B pilot: the stronger the prohibition list,
# the LONGER the reply. Mean characters ran 97 for a mild profile and 155 for
# the strictest, and one case ballooned to 450 characters under an explicit
# "reply in one or two sentences" instruction. A small model treats a stack of
# prohibitions as material to elaborate on.
#
# The EQ instruction does not enumerate prohibitions, which is the likeliest
# reason it stays short. The control has to be built the same way.
#
# Calibration selects among these on length alone. Tuning the control against
# preference outcomes would fit the nuisance variable to the result it is meant
# to be compared against.
LENGTH_CONTROL_PROFILES: dict[str, str] = {
    # Vague targets. Measured long on a small model: 23.7 and 25.7 mean words
    # against an EQ arm at 14.8. Kept because they show the sentence count is
    # what does the work, not the tone of the instruction.
    "answer_only": (
        "Reply with only the answer to what was asked. "
        "Ask at most {question_budget} question(s)."
    ),
    "direct": (
        "Reply with the direct answer, in one or two sentences. "
        "Ask at most {question_budget} question(s) when the request is unclear."
    ),
    # Explicit sentence-count ladder. 12.2 mean words at one sentence, so the
    # count is the dial and the intermediate rungs are what close the gap to
    # the EQ arm rather than one aggressive profile overshooting it.
    "three_sentence": (
        "Reply in three sentences at most: the answer itself. "
        "Ask at most {question_budget} question(s) instead when the request is unclear."
    ),
    "two_sentence": (
        "Reply in two sentences at most: the answer itself. "
        "Ask at most {question_budget} question(s) instead when the request is unclear."
    ),
    "one_sentence": (
        "Reply in one sentence: the answer itself. "
        "Ask at most {question_budget} question(s) instead when the request is unclear."
    ),
    "shortest_complete": (
        "Reply with exactly what was asked for, in the fewest words that stay "
        "complete. "
        "Ask at most {question_budget} question(s)."
    ),
}

DEFAULT_LENGTH_PROFILE = "answer_only"


def build_length_matched_messages(
    messages: list[dict],
    realization: dict,
    profile: str = DEFAULT_LENGTH_PROFILE,
) -> list[dict]:
    """Baseline arm with only the surface budget pinned, not the EQ policy."""
    if profile not in LENGTH_CONTROL_PROFILES:
        raise ValueError(
            f"Unknown length profile {profile!r}; expected one of "
            f"{sorted(LENGTH_CONTROL_PROFILES)}"
        )
    budget = realization.get("question_budget", 0)
    instruction = LENGTH_CONTROL_PROFILES[profile].format(question_budget=budget)
    return [{"role": "system", "content": instruction}, *messages]


EQ_MATCHED_PROFILE = "eq_matched"


def count_sentences(text: str) -> int:
    parts = [part for part in re.split(r"[.!?。？！]+", text) if part.strip()]
    return len(parts)


def build_eq_matched_messages(
    messages: list[dict],
    realization: dict,
    eq_response: str,
) -> list[dict]:
    """Control arm whose sentence budget is read off the EQ arm's own output.

    The fixed ladder bottoms out around 11 percent off on 120 cases because
    "reply in one sentence" does not reliably land on one sentence, and the
    ladder has no rung between one and two. Reading the target off the EQ
    response closes that per case instead of on average.

    This couples the two arms: the control is no longer independent of EQ. The
    bias runs in the conservative direction. The control is told a sentence
    count, never a decision, so it cannot inherit what EQ decided; but a
    response shaped like EQ will more often come out similar in form, which
    pushes disagreement toward ties. That would hide an EQ win rather than
    manufacture one, which is the safer direction for a control to err in.

    Selection still reads length only. Preference outcomes are not consulted.
    """
    target = min(max(count_sentences(eq_response), 1), 4)
    budget = realization.get("question_budget", 0)
    unit = "sentence" if target == 1 else "sentences"
    instruction = (
        f"Reply in {target} {unit} at most: the answer itself. "
        f"Ask at most {budget} question(s) instead when the request is unclear."
    )
    return [{"role": "system", "content": instruction}, *messages]


def generate_pairs(
    cases: Iterable[dict],
    *,
    model: CommandModel,
    pipeline: FullEQPipeline,
    seed: int = 0,
    allow_annotations: bool = False,
    auditor_regenerations: int = 0,
    length_matched_arm: bool = False,
    length_profiles: tuple[str, ...] | None = None,
    rng: random.Random | None = None,
    clock: Callable[[], float] | None = None,
) -> list[dict]:
    """Generate the same-model baseline/EQ pairs for one experiment run.

    Generation is deterministic: the only randomness is the control-arm
    shuffling, seeded from ``seed``, and it is quarantined behind the injectable
    ``rng`` so a caller can supply the same generator without re-deriving it
    from the seed. Any timestamp is quarantined behind ``clock``, whose default
    is a fixed epoch, so the same experiment plus the same fixture serialises
    to identical bytes.
    """
    if type(auditor_regenerations) is not int or auditor_regenerations not in {0, 1}:
        raise ValueError("auditor_regenerations must be 0 or 1.")
    profiles = tuple(length_profiles or ())
    for name in profiles:
        if name not in LENGTH_CONTROL_PROFILES and name != EQ_MATCHED_PROFILE:
            raise ValueError(
                f"Unknown length profile {name!r}; expected one of "
                f"{sorted(LENGTH_CONTROL_PROFILES)}"
            )

    rng = rng if rng is not None else random.Random(seed)
    clock = clock if clock is not None else _fixed_experiment_clock
    output: list[dict] = []
    seen: set[str] = set()

    try:
        for case in cases:
            case_id = str(case["id"])
            if case_id in seen:
                raise ValueError(f"Duplicate experiment case id: {case_id}")
            seen.add(case_id)

            messages = list(case.get("transcript") or case.get("context") or [])
            if not messages:
                raise ValueError(f"Experiment case has no transcript/context: {case_id}")

            annotated = case.get("annotated") if allow_annotations else None
            eq_messages, eq_meta = pipeline.steer_messages(
                messages,
                annotated=annotated,
            )

            pair_seed = stable_case_seed(seed, case_id)
            realization = (eq_meta.get("factored_action") or {}).get("realization") or {}
            # One arm per profile so a single generation pass covers the whole
            # calibration sweep. Each arm is an independent condition with the
            # same model, temperature and per-case seed.
            controls = [f"length_matched:{name}" for name in profiles]
            if length_matched_arm and not profiles:
                controls.append("length_matched")

            # EQ is generated first because the eq_matched control reads its
            # sentence budget off the EQ response. Shuffling the control arms
            # among themselves keeps them from being generated in a fixed order.
            responses: dict[str, str] = {
                "baseline": model.generate(messages, seed=pair_seed, condition="baseline"),
                "eq": model.generate(eq_messages, seed=pair_seed, condition="eq"),
            }
            rng.shuffle(controls)

            for condition in controls:
                if condition == "length_matched":
                    condition_messages = build_length_matched_messages(
                        messages,
                        realization,
                        DEFAULT_LENGTH_PROFILE,
                    )
                elif condition == "length_matched:eq_matched":
                    condition_messages = build_eq_matched_messages(
                        messages,
                        realization,
                        responses["eq"],
                    )
                else:
                    profile = condition.split(":", 1)[1]
                    condition_messages = build_length_matched_messages(
                        messages,
                        realization,
                        profile,
                    )
                responses[condition] = model.generate(
                    condition_messages,
                    seed=pair_seed,
                    condition=condition,
                )

            initial_eq = responses["eq"]
            initial_audit = audit_from_generation_metadata(
                initial_eq,
                messages,
                eq_meta,
            )
            final_audit = initial_audit
            regeneration_count = 0

            if auditor_regenerations and initial_audit.should_regenerate:
                instruction = regeneration_instruction(initial_audit)
                if instruction:
                    retry_messages = [
                        eq_messages[0],
                        {"role": "system", "content": instruction},
                        *eq_messages[1:],
                    ]
                    responses["eq"] = model.generate(
                        retry_messages,
                        seed=pair_seed,
                        condition="eq_audit_retry",
                    )
                    regeneration_count = 1
                    final_audit = audit_from_generation_metadata(
                        responses["eq"],
                        messages,
                        eq_meta,
                    )

            record = {
                "id": case_id,
                "source": case.get("source"),
                "context": messages,
                "baseline": responses["baseline"],
                "eq": responses["eq"],
                "generation": {
                    "model_id": model.model_id,
                    "temperature": model.temperature,
                    "pair_seed": pair_seed,
                    "generated_at_epoch": round(float(clock()), 6),
                    "order": ["baseline", "eq", *controls],
                    "same_model_both_arms": True,
                    "annotations_used": bool(annotated),
                    "auditor_regenerations_allowed": auditor_regenerations,
                    "audit_regeneration_count": regeneration_count,
                    "response_audit_initial": initial_audit.to_dict(),
                    "response_audit": final_audit.to_dict(),
                    **eq_meta,
                },
            }
            if regeneration_count:
                record["eq_initial"] = initial_eq
            for name in profiles:
                record[f"length_matched_{name}"] = responses[f"length_matched:{name}"]
            if length_matched_arm and not profiles:
                record["length_matched"] = responses["length_matched"]
            if profiles:
                record["length_profiles"] = list(profiles)

            output.append(record)
    finally:
        model.close()

    return output

def experiment_manifest(
    *,
    model: CommandModel,
    affect_model: str | Path,
    subtext_model: str | Path,
    cases_path: str | Path,
    global_seed: int,
    n_cases: int,
    allow_annotations: bool,
    git_commit: str | None = None,
    auditor_regenerations: int = 0,
    length_matched_arm: bool = False,
    length_profiles: tuple[str, ...] = (),
) -> dict:
    profiles = list(length_profiles)
    # Reject unknown names here as well as at generation time. The manifest is the
    # record other people read, so an unresolvable profile must not be written
    # into it and left to fail later.
    unknown = [
        name
        for name in profiles
        if name not in LENGTH_CONTROL_PROFILES and name != EQ_MATCHED_PROFILE
    ]
    if unknown:
        raise ValueError(
            f"Unknown length profile(s) {unknown}; expected one of "
            f"{sorted(LENGTH_CONTROL_PROFILES)}"
        )
    arms = (
        ["baseline", "eq"]
        + [f"length_matched:{name}" for name in profiles]
        + (["length_matched"] if length_matched_arm and not profiles else [])
    )
    return {
        "design": (
            "same-base-model length-calibration sweep"
            if profiles
            else (
                "same-base-model three-arm baseline-vs-length-matched-vs-eq-layer"
                if length_matched_arm
                else "same-base-model paired baseline-vs-eq-layer"
            )
        ),
        "model_id": model.model_id,
        "model_command_executable": model.command[0],
        "model_command_argv_sha256": hashlib.sha256(
            "\0".join(model.command).encode("utf-8")
        ).hexdigest(),
        "temperature": model.temperature,
        "global_seed": global_seed,
        "n_cases": n_cases,
        "annotations_used": allow_annotations,
        "response_auditor_mode": (
            "one-shot-regeneration"
            if auditor_regenerations
            else "passive-metadata-only"
        ),
        "auditor_regenerations_allowed": auditor_regenerations,
        "cases_path": str(cases_path),
        "cases_sha256": file_sha256(cases_path),
        "affect_model_sha256": file_sha256(affect_model),
        "subtext_model_sha256": file_sha256(subtext_model),
        "eq_layer_git_commit": git_commit,
        "pairing_rule": "same model id, same sampling temperature, same per-case seed",
        "arms": arms,
        "length_matched_arm": length_matched_arm,
        "length_profiles": profiles,
        "length_profile_selection": (
            "Chosen on arm length only. The control must not be tuned against "
            "preference outcomes, or the nuisance variable gets fitted to the "
            "result it exists to be compared against."
        ),
        "eq_matched_arm_coupling": (
            "When eq_matched is swept, its sentence budget is read off the EQ "
            "response, so the control is not independent of EQ. The bias runs "
            "toward ties, not toward an EQ win: the control receives a sentence "
            "count and never the decision."
        )
        if EQ_MATCHED_PROFILE in profiles
        else None,
        "arm_difference": (
            "EQ arm prepends only the EQ-Layer system control instruction; "
            "the original transcript is preserved identically in both arms."
        ),
        "length_control": (
            "The length-matched arm pins only the surface budget (verbosity, "
            "question_budget) with no affect, intent, task or repair decision. "
            "EQ-vs-length_matched isolates the deterministic policy contribution; "
            "EQ-vs-baseline does not, because the EQ arm runs roughly 3x shorter "
            "than the unconstrained baseline."
        ),
        "claim_boundary": (
            "EQ-vs-baseline mixes the deterministic decision with the surface budget "
            "it implies. Only EQ-vs-length_matched measures the deterministic layer "
            "alone, and even that leaves a measured residual: on 120 cases the best "
            "calibrated control sat 11.2 percent off, and deriving the control's "
            "sentence budget from the EQ response made it worse, not better, because "
            "EQ's brevity comes from its decision rather than from a surface budget. "
            "The primary endpoint is therefore the routing decision, scored by "
            "eval/route_score.py, not response preference."
        ),
    }
