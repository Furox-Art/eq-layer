from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter
from dataclasses import dataclass

COARSE_DISCOURSE_URL = (
    "https://zissou.infosci.cornell.edu/convokit/datasets/"
    "reddit-coarse-discourse-corpus/reddit-coarse-discourse-corpus.zip"
)

_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_ROWS = 1_000_000
_MAX_LINE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class CoarseDiscourseExample:
    utterance_id: str
    text: str
    label: str
    conversation_id: str
    reply_to: str | None
    context_text: str = ""

    @property
    def model_text(self) -> str:
        if self.context_text:
            return f"{self.context_text}\n[REPLY]\n{self.text}"
        return self.text


def download_archive() -> bytes:
    from ._fetch import fetch_bytes

    return fetch_bytes(
        COARSE_DISCOURSE_URL,
        headers={"User-Agent": "eq-layer-coarse-discourse/0.1"},
        timeout=120,
        maximum=_MAX_ARCHIVE_BYTES,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_member(names: list[str], suffix: str) -> str:
    matches = [name for name in names if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} member, found {matches}")
    return matches[0]


def load_examples(data: bytes) -> tuple[list[CoarseDiscourseExample], list[str]]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        utterances_member = _find_member(names, "utterances.jsonl")
        examples: list[CoarseDiscourseExample] = []

        rows = []
        with archive.open(utterances_member) as fh:
            while True:
                raw = fh.readline(_MAX_LINE_BYTES + 1)
                if not raw:
                    break
                if len(raw) > _MAX_LINE_BYTES:
                    raise ValueError(
                        f"utterances.jsonl line exceeds {_MAX_LINE_BYTES} bytes")
                if not raw.strip():
                    continue
                if len(rows) >= _MAX_ROWS:
                    raise ValueError(
                        f"utterances.jsonl exceeds {_MAX_ROWS} rows")
                try:
                    rows.append(json.loads(raw.decode("utf-8")))
                except (UnicodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"utterances.jsonl: invalid JSON row: {exc}") from exc

        text_by_id = {
            str(row.get("id") or ""): str(row.get("text") or "").strip()
            for row in rows
            if row.get("id") is not None
        }

        for row in rows:
            text = str(row.get("text") or "").strip()
            meta = row.get("meta") or {}
            label = str(meta.get("majority_type") or "").strip().lower()
            if not text or not label:
                continue

            utterance_id = str(row.get("id") or "")
            conversation_id = str(
                row.get("conversation_id")
                or row.get("root")
                or utterance_id
            )
            reply_raw = row.get("reply_to")
            if reply_raw is None:
                reply_raw = row.get("reply-to")
            reply_to = str(reply_raw) if reply_raw is not None else None

            examples.append(
                CoarseDiscourseExample(
                    utterance_id=utterance_id,
                    text=text,
                    label=label,
                    conversation_id=conversation_id,
                    reply_to=reply_to,
                    context_text=text_by_id.get(reply_to or "", ""),
                )
            )
        return examples, names


def inventory(examples: list[CoarseDiscourseExample]) -> dict:
    counts = Counter(example.label for example in examples)
    return {
        "examples": len(examples),
        "conversations": len({x.conversation_id for x in examples if x.conversation_id}),
        "labels": dict(sorted(counts.items())),
    }
