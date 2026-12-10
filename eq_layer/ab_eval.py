from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from .json_contract import loads as strict_json_loads
from .response_experiment import EQ_MATCHED_PROFILE, LENGTH_CONTROL_PROFILES

DIMENSIONS = (
    "intent_fidelity",
    "appropriateness",
    "actionability",
    "non_patronizing",
    "overall",
)


def load_jsonl(path: str | Path) -> list[dict]:
    """Read human-evaluation artifacts without ambiguous JSON interpretation."""
    rows: list[dict] = []
    with open(path, "rb") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid UTF-8 in evaluation JSON: {exc}") from exc
            try:
                row = strict_json_loads(line)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid evaluation JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: evaluation row must be an object")
            rows.append(row)
    return rows


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    # Serialize and encode every row before touching the target: a
    # non-finite or unencodable row must not truncate existing output.
    encoded: list[bytes] = []
    for row in rows:
        try:
            text = json.dumps(row, ensure_ascii=False, allow_nan=False)
            encoded.append(text.encode("utf-8"))
        except (ValueError, UnicodeEncodeError) as exc:
            raise ValueError(f"cannot serialize JSONL row: {exc}") from exc
    with open(path, "wb") as fh:
        for line in encoded:
            fh.write(line + b"\n")


def prepare_blinded(
    pairs: list[dict],
    *,
    seed: int = 0,
    arm_names: tuple[str, str] = ("eq", "baseline"),
) -> tuple[list[dict], dict]:
    """Randomize the two response sides and return ballot + separate decode key.

    arm_names labels (eq, baseline) in the decode key so the key can describe an
    arm honestly. The primary endpoint compares the EQ response against the
    calibrated length-matched control rather than against the raw baseline, and
    calling that control "baseline" in the artifact would misdescribe it.
    """
    eq_arm, control_arm = arm_names
    rng = random.Random(seed)
    ballot: list[dict] = []
    key: dict[str, dict[str, str]] = {}

    seen: set[str] = set()
    for row in pairs:
        case_id = row["id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("A/B case id must be a non-empty string")
        if case_id in seen:
            raise ValueError(f"Duplicate A/B case id: {case_id}")
        seen.add(case_id)

        baseline = row["baseline"]
        eq_response = row["eq"]
        if (
            not isinstance(baseline, str)
            or not isinstance(eq_response, str)
            or not baseline.strip()
            or not eq_response.strip()
        ):
            raise ValueError(f"A/B responses must be non-empty strings: {case_id}")
        source = row.get("source") or {}
        if not isinstance(source, dict):
            raise ValueError(f"A/B case source must be an object: {case_id}")

        eq_is_a = bool(rng.getrandbits(1))
        response_a = eq_response if eq_is_a else baseline
        response_b = baseline if eq_is_a else eq_response
        key[case_id] = {
            "A": eq_arm if eq_is_a else control_arm,
            "B": control_arm if eq_is_a else eq_arm,
        }
        ballot.append(
            {
                "id": case_id,
                "stratum": source.get("stratum"),
                "context": row.get("context", []),
                "response_A": response_a,
                "response_B": response_b,
                "ratings": {dimension: "" for dimension in DIMENSIONS},
            }
        )

    return ballot, key


@dataclass(frozen=True)
class PreferenceSummary:
    wins: int
    losses: int
    ties: int
    win_rate_non_tie: float | None
    wilson_low: float | None
    wilson_high: float | None
    exact_p_two_sided: float | None


def _wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a positive finite number")
    if total <= 0:
        raise ValueError("Wilson interval requires total > 0.")
    p = successes / total
    denom = 1.0 + (z * z) / total
    centre = (p + (z * z) / (2.0 * total)) / denom
    margin = (
        z
        * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
        / denom
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _binom_two_sided_half(successes: int, total: int) -> float:
    """Exact two-sided sign test under p=0.5, summing equally/less likely outcomes."""
    if type(total) is not int or type(successes) is not int:
        raise ValueError("Binomial successes and total must be integers.")
    if total <= 0:
        raise ValueError("Binomial test requires total > 0.")
    if successes < 0 or successes > total:
        raise ValueError("Binomial successes must lie within [0, total].")
    observed = math.comb(total, successes)
    numerator = 0
    ways = 1
    for k in range(total + 1):
        if ways <= observed:
            numerator += ways
        if k < total:
            # Exact integer recurrence: C(total, k+1) = C(total, k) *
            # (total - k) / (k + 1), always exactly divisible.
            ways = ways * (total - k) // (k + 1)
    return min(1.0, numerator / (2 ** total))


def summarize(wins: int, losses: int, ties: int) -> PreferenceSummary:
    for name, value in (("wins", wins), ("losses", losses), ("ties", ties)):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    non_ties = wins + losses
    if non_ties == 0:
        return PreferenceSummary(
            wins=wins,
            losses=losses,
            ties=ties,
            win_rate_non_tie=None,
            wilson_low=None,
            wilson_high=None,
            exact_p_two_sided=None,
        )

    low, high = _wilson_interval(wins, non_ties)
    return PreferenceSummary(
        wins=wins,
        losses=losses,
        ties=ties,
        win_rate_non_tie=round(wins / non_ties, 4),
        wilson_low=round(low, 4),
        wilson_high=round(high, 4),
        exact_p_two_sided=round(_binom_two_sided_half(wins, non_ties), 6),
    )


_LENGTH_MATCHED_PREFIX = "length_matched:"


def _is_supported_control_arm(arm: object) -> bool:
    """Whether a decode key may name ``arm`` as the control side of a pair.

    The primary endpoint compares EQ against the calibrated length-matched
    control, so a decode key that honestly names that control has to be
    scorable. ``length_matched:<profile>`` is only accepted for a profile the
    generator can actually build.
    """
    if not isinstance(arm, str):
        return False
    if arm in {"baseline", "length_matched"}:
        return True
    if not arm.startswith(_LENGTH_MATCHED_PREFIX):
        return False
    profile = arm[len(_LENGTH_MATCHED_PREFIX):]
    if profile in LENGTH_CONTROL_PROFILES or profile == EQ_MATCHED_PROFILE:
        return True
    return False


def _is_blinded_pair(first: object, second: object) -> bool:
    """Exactly one side is the EQ arm and the other is a supported control arm."""
    if first == "eq":
        return _is_supported_control_arm(second)
    if second == "eq":
        return _is_supported_control_arm(first)
    return False


def _normalized_category(arm: str) -> str:
    """Collapse an arm name onto the category the statistics are computed over.

    Preference counts and Fleiss' kappa must not depend on which control arm
    the ballot was built from, so every supported control arm collapses onto
    ``"control"``.
    """
    if arm in ("eq", "tie", "control"):
        return arm
    if _is_supported_control_arm(arm):
        return "control"
    raise ValueError(f"Unsupported vote category: {arm!r}")


def _control_arm(mapping: dict[str, str]) -> str:
    """The original control arm name of an already validated blinded mapping."""
    if mapping["A"] == "eq":
        return mapping["B"]
    return mapping["A"]


def _validate_decode_arms(case_id: str, key: dict) -> dict[str, str]:
    """A blinded pair must decode to one EQ arm and one control arm."""
    mapping = key.get(case_id)
    if mapping is None:
        raise ValueError(f"Missing decode key for case: {case_id}")
    if (
        not isinstance(mapping, dict)
        or set(mapping) != {"A", "B"}
        or not _is_blinded_pair(mapping["A"], mapping["B"])
    ):
        raise ValueError(f"Invalid or non-blinded decode key for case: {case_id}")
    return mapping


def score_blinded(
    rated_ballot: list[dict],
    key: dict,
    *,
    exclude_ids: set[str] | None = None,
) -> dict:
    counts = {
        dimension: {"wins": 0, "losses": 0, "ties": 0}
        for dimension in DIMENSIONS
    }
    excluded: list[str] = []
    control_arms: set[str] = set()
    seen_ids: set[str] = set()

    for row in rated_ballot:
        case_id = str(row["id"])
        if case_id in seen_ids:
            raise ValueError(f"Duplicate case id in rated ballot: {case_id}")
        seen_ids.add(case_id)
        if exclude_ids and case_id in exclude_ids:
            excluded.append(case_id)
            continue
        arm_mapping = _validate_decode_arms(case_id, key)
        control_arms.add(_control_arm(arm_mapping))
        ratings = row.get("ratings") or {}
        for dimension in DIMENSIONS:
            vote = str(ratings.get(dimension, "")).strip().upper()
            if vote not in {"A", "B", "TIE"}:
                raise ValueError(
                    f"{case_id}/{dimension}: expected A, B, or tie; got {vote!r}"
                )

            if vote == "TIE":
                counts[dimension]["ties"] += 1
                continue

            winner = arm_mapping[vote]
            # _validate_decode_arms already proves the target is eq or a control arm.
            if _normalized_category(winner) == "eq":
                counts[dimension]["wins"] += 1
            else:
                counts[dimension]["losses"] += 1

    report = {
        "design": "blind-pairwise-human-evaluation",
        "unit": "case-level paired preference",
        "control_arms": sorted(control_arms),
        "excluded_ids": sorted(excluded),
        "n_excluded": len(excluded),
        "dimensions": {},
    }
    for dimension, values in counts.items():
        summary = summarize(**values)
        report["dimensions"][dimension] = {
            "eq_wins": summary.wins,
            "eq_losses": summary.losses,
            "ties": summary.ties,
            "eq_win_rate_non_tie": summary.win_rate_non_tie,
            "wilson_95_low": summary.wilson_low,
            "wilson_95_high": summary.wilson_high,
            "exact_sign_test_p_two_sided": summary.exact_p_two_sided,
        }
    return report


def _decoded_vote(row: dict, key: dict, dimension: str) -> str:
    case_id = str(row["id"])
    arm_mapping = _validate_decode_arms(case_id, key)
    ratings = row.get("ratings") or {}
    vote = str(ratings.get(dimension, "")).strip().upper()
    if vote == "TIE":
        return "tie"
    if vote not in {"A", "B"}:
        raise ValueError(
            f"{case_id}/{dimension}: expected A, B, or tie; got {vote!r}"
        )
    # _validate_decode_arms has already rejected every other mapping target.
    return arm_mapping[vote]


def _fleiss_kappa(case_votes: list[list[str]]) -> float | None:
    if not case_votes:
        return None
    n_raters = len(case_votes[0])
    if n_raters < 2 or any(len(votes) != n_raters for votes in case_votes):
        return None

    categories = ("eq", "control", "tie")
    normalized = [
        [_normalized_category(vote) for vote in votes] for votes in case_votes
    ]
    p_i = []
    totals = {category: 0 for category in categories}

    for votes in normalized:
        counts = {category: votes.count(category) for category in categories}
        for category in categories:
            totals[category] += counts[category]
        agreement = (
            sum(count * count for count in counts.values()) - n_raters
        ) / (n_raters * (n_raters - 1))
        p_i.append(agreement)

    p_bar = sum(p_i) / len(p_i)
    denom = len(normalized) * n_raters
    marginals = {
        category: totals[category] / denom
        for category in categories
    }
    p_e = sum(value * value for value in marginals.values())
    if math.isclose(1.0 - p_e, 0.0):
        return None
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def score_multiple_blinded(
    rated_ballots: dict[str, list[dict]],
    key: dict,
) -> dict:
    """Aggregate multiple blinded raters without treating rater-votes as cases."""
    if len(rated_ballots) < 2:
        raise ValueError("Multi-rater scoring requires at least two raters.")

    case_ids: list[str] | None = None
    rows_by_rater: dict[str, dict[str, dict]] = {}

    for rater_id, ballot in rated_ballots.items():
        mapping = {str(row["id"]): row for row in ballot}
        if len(mapping) != len(ballot):
            raise ValueError(f"Duplicate case id in rater ballot: {rater_id}")
        current_ids = sorted(mapping)
        if case_ids is None:
            case_ids = current_ids
        elif current_ids != case_ids:
            raise ValueError("All raters must score the same case ids.")
        rows_by_rater[rater_id] = mapping

    assert case_ids is not None
    if not case_ids:
        raise ValueError("Multi-rater scoring requires at least one rated case.")
    report = {
        "design": "blind-pairwise-multi-rater-human-evaluation",
        "n_raters": len(rated_ballots),
        "n_cases": len(case_ids),
        "dimensions": {},
        "rater_reports": {},
    }

    for rater_id, ballot in rated_ballots.items():
        report["rater_reports"][rater_id] = score_blinded(ballot, key)

    report["control_arms"] = sorted(
        {_control_arm(_validate_decode_arms(case_id, key)) for case_id in case_ids}
    )

    for dimension in DIMENSIONS:
        majority_wins = 0
        majority_losses = 0
        majority_ties = 0
        per_case_votes: list[list[str]] = []

        for case_id in case_ids:
            votes = [
                _normalized_category(
                    _decoded_vote(rows_by_rater[rater_id][case_id], key, dimension)
                )
                for rater_id in sorted(rows_by_rater)
            ]
            per_case_votes.append(votes)
            eq_votes = votes.count("eq")
            control_votes = votes.count("control")
            if eq_votes > control_votes:
                majority_wins += 1
            elif control_votes > eq_votes:
                majority_losses += 1
            else:
                majority_ties += 1

        summary = summarize(majority_wins, majority_losses, majority_ties)
        report["dimensions"][dimension] = {
            "case_majority_eq_wins": summary.wins,
            "case_majority_eq_losses": summary.losses,
            "case_majority_ties": summary.ties,
            "case_majority_eq_win_rate_non_tie": summary.win_rate_non_tie,
            "wilson_95_low": summary.wilson_low,
            "wilson_95_high": summary.wilson_high,
            "exact_sign_test_p_two_sided": summary.exact_p_two_sided,
            "fleiss_kappa": _fleiss_kappa(per_case_votes),
        }

    return report
