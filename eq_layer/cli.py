"""Command-line interface for the EQ-Layer control pass."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace

from ._deps import ML_INSTALL_COMMAND, OptionalDependencyError, ml_extra_available
from .json_contract import loads as strict_json_loads

_MAX_INPUT_BYTES = 16 * 1024 * 1024
_MAX_MESSAGES = 10_000
_MAX_MESSAGE_CHARS = 1_000_000


def _load_messages(raw: str) -> list[dict]:
    payload = strict_json_loads(raw)
    if isinstance(payload, dict):
        payload = payload.get("messages")
    if not isinstance(payload, list) or not payload:
        raise ValueError("Input must be a non-empty JSON list or {messages:[...]}.")
    if len(payload) > _MAX_MESSAGES:
        raise ValueError(
            f"message count {len(payload)} exceeds the maximum of {_MAX_MESSAGES}")
    messages: list[dict] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"message {index} must be an object")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or role not in {"user", "assistant", "system"}:
            raise ValueError(f"message {index} has unsupported role {role!r}")
        if not isinstance(content, str):
            raise ValueError(f"message {index} content must be a string")
        if len(content) > _MAX_MESSAGE_CHARS:
            raise ValueError(
                f"message {index} content exceeds the maximum of "
                f"{_MAX_MESSAGE_CHARS} characters")
        if not content.strip():
            raise ValueError(f"message {index} has empty content")
        try:
            content.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError(f"message {index} content must be valid UTF-8") from exc
        messages.append({"role": role, "content": content})
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("Transcript must contain at least one user turn.")
    return messages


def _intent_adapter(mode: str):
    from .intent import HeuristicIntent
    from .trained_intent import TrainedIntent

    if mode == "heuristic":
        return HeuristicIntent(), "heuristic"
    try:
        return TrainedIntent.from_bundled(), "trained-tfidf-logreg"
    except OptionalDependencyError:
        if mode == "learned":
            raise
        # A missing optional extra is not a routing failure: degrade to the
        # zero-dependency heuristic path and say which backend answered.
        return HeuristicIntent(), "heuristic-fallback-no-ml-extra"


def _lightweight_route(messages: list[dict], intent_mode: str) -> dict:
    from .affect import HeuristicAffect
    from .dialogue_reference import infer_dialogue_reference
    from .interaction import infer_interaction_quality, infer_repair_state
    from .policies import Selector
    from .steer import Steer

    state = HeuristicAffect().infer(messages, turn_index=len(messages))
    intent_adapter, intent_backend = _intent_adapter(intent_mode)
    intent = intent_adapter.infer(messages)
    # Session-scoped preferences are explicit user instructions for the whole
    # conversation; fold them into the intent constraints so realization
    # honors them instead of silently dropping inferred state.
    from .preferences import infer_session_preferences

    prefs = infer_session_preferences(messages)
    extra_constraints: list[str] = []
    if prefs.verbosity == "low":
        extra_constraints.append("brief")
    elif prefs.verbosity == "high":
        extra_constraints.append("detailed")
    if prefs.directness == "high":
        extra_constraints.append("direct")
    if prefs.no_guess:
        extra_constraints.append("no_guess")
    if prefs.scope_limited:
        extra_constraints.append("scope_limited")
    merged_constraints = tuple(dict.fromkeys([*intent.constraints, *extra_constraints]))
    if merged_constraints != intent.constraints:
        intent = replace(intent, constraints=merged_constraints)
    repair = infer_repair_state(messages)
    interaction_quality = infer_interaction_quality(messages)
    reference = infer_dialogue_reference(messages)
    selection = Selector().select(state, intent)
    steer = Steer.build(
        selection.policy,
        intent,
        repair=repair,
        interaction_quality=interaction_quality,
        reference=reference,
    )
    return {
        "runtime_mode": "lightweight-local",
        "intent_backend": intent_backend,
        "policy": {
            "name": selection.policy.name,
            "register": selection.policy.register.value,
        },
        "affect": asdict(state),
        "intent": asdict(intent),
        "repair": asdict(repair),
        "interaction_quality": asdict(interaction_quality),
        "reference": asdict(reference),
        "factored_action": steer.action.to_dict() if steer.action else None,
        "system_instruction": steer.system_instruction(),
        "claim_boundary": (
            "Lightweight routing is a portable control pass, not the full learned "
            "research pipeline and not proof of emotional intelligence."
        ),
    }


def _full_route(messages: list[dict], affect_model: str, subtext_model: str) -> dict:
    from .response_experiment import FullEQPipeline

    pipeline = FullEQPipeline.load(affect_model, subtext_model)
    steered, metadata = pipeline.steer_messages(messages)
    instruction = (
        steered[0]["content"]
        if steered and steered[0].get("role") == "system"
        else ""
    )
    return {
        "runtime_mode": "full-learned",
        "intent_backend": "trained-tfidf-logreg",
        "metadata": metadata,
        "factored_action": metadata.get("factored_action"),
        "system_instruction": instruction,
        "claim_boundary": (
            "Full learned routing uses trained EQ-Layer components; response-quality "
            "improvement still requires empirical evaluation."
        ),
    }


def _route(args: argparse.Namespace) -> int:
    if args.messages_json is not None:
        raw = args.messages_json
        if len(raw) > _MAX_INPUT_BYTES:
            raise ValueError(
                f"transcript JSON exceeds the maximum of {_MAX_INPUT_BYTES} bytes")
    else:
        buffer = getattr(sys.stdin, "buffer", None)
        if buffer is not None:
            raw_bytes = buffer.read(_MAX_INPUT_BYTES + 1)
            if len(raw_bytes) > _MAX_INPUT_BYTES:
                raise ValueError(
                    f"transcript JSON exceeds the maximum of {_MAX_INPUT_BYTES} bytes")
            raw = raw_bytes.decode("utf-8")
        else:
            # Text-mode stdin (e.g. io.StringIO in tests/embeddings): the
            # character count bounds the UTF-8 byte count closely enough
            # for a CLI input cap.
            raw = sys.stdin.read(_MAX_INPUT_BYTES + 1)
            if len(raw) > _MAX_INPUT_BYTES:
                raise ValueError(
                    f"transcript JSON exceeds the maximum of {_MAX_INPUT_BYTES} bytes")
    if not raw.strip():
        raise ValueError("Provide transcript JSON with --messages-json or stdin")
    messages = _load_messages(raw)
    if bool(args.affect_model) != bool(args.subtext_model):
        raise ValueError("--affect-model and --subtext-model must be supplied together")
    if args.affect_model:
        if args.intent_mode != "auto":
            print(
                "eq-layer: warning: --intent-mode is ignored on the full "
                "learned route (--affect-model/--subtext-model)",
                file=sys.stderr,
            )
        result = _full_route(messages, args.affect_model, args.subtext_model)
    else:
        result = _lightweight_route(messages, args.intent_mode)
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


def _doctor() -> int:
    from . import __version__

    ml_available = ml_extra_available()
    payload = {
        "package": "eq-layer",
        "version": __version__,
        "python": sys.version.split()[0],
        "ml_extra_available": ml_available,
    }
    if not ml_available:
        payload["ml_extra_hint"] = (
            f"Optional ML dependencies are unavailable. Install with: {ML_INSTALL_COMMAND}"
        )
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eq-layer")
    sub = parser.add_subparsers(dest="command", required=True)

    route = sub.add_parser("route", help="Emit an inspectable EQ-Layer control decision.")
    route.add_argument("--messages-json")
    route.add_argument(
        "--intent-mode",
        choices=("auto", "learned", "heuristic"),
        default="auto",
    )
    route.add_argument("--affect-model")
    route.add_argument("--subtext-model")
    route.add_argument("--pretty", action="store_true")
    route.set_defaults(handler=_route)

    doctor = sub.add_parser("doctor", help="Report local EQ-Layer runtime availability.")
    doctor.set_defaults(handler=lambda _args: _doctor())
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except OptionalDependencyError as exc:
        # A missing optional extra is a configuration problem, not a usage
        # error: report it on stderr with the install command and exit 2
        # without dumping the usage block on top of the actionable message.
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, json.JSONDecodeError, ImportError, OSError) as exc:
        # ArgumentParser.error terminates with SystemExit(2).
        parser.error(str(exc))
        return 2  # pragma: no cover - parser.error raises SystemExit


if __name__ == "__main__":
    raise SystemExit(main())
