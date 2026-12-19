"""Read instruction-only annotations and compile portable text spans for offline use."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from groundingvln.common.route import preserve_landmark_reference_cues
from groundingvln.policy.parsing import _normalize_decomposition_target

REVIEWED = Path(__file__).parents[1] / "configs" / "decompositions" / "reviewed.json"
TURNS = {"turn", "turn around", "turn left", "turn right"}


def text_key(instruction):
    text = instruction.strip()
    if not text:
        raise ValueError("An instruction cannot be empty")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(value):
    return re.findall(r"\w+", value.casefold())


def validate(instruction, target):
    """Require the entire instruction in order and a nonempty checklist per step."""
    if not isinstance(target, dict) or not isinstance(target.get("subtasks"), list):
        raise ValueError("Missing instruction subtasks")
    items = target["subtasks"]
    if not items:
        raise ValueError("Empty instruction decomposition")
    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("subtask"), str)
            or not item["subtask"].strip()
        ):
            raise ValueError("Missing subtask text")
        cues = item.get("key_objects_or_locations")
        if (
            not isinstance(cues, list)
            or not cues
            or not all(isinstance(v, str) and v.strip() for v in cues)
        ):
            raise ValueError("Expected a nonempty checklist of strings")
    target = _normalize_decomposition_target(target)
    if words(" ".join(t["subtask"] for t in target["subtasks"])) != words(instruction):
        raise ValueError("Subtasks do not cover the original instruction in order")
    return target


def _slice(text, span):
    a, b = span
    if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
        raise ValueError("Invalid annotation span")
    return text[a:b]


def decode(instruction, records):
    """Rebuild literal subtask text and cues from half-open character intervals."""
    subtasks = []
    for record in records:
        text = _slice(instruction.strip(), record["span"])
        # Offsets are relative to the raw source. Some reviewed annotations
        # normalize only a subset of the line breaks or repeated spaces.
        for start, end, replacement in reversed(record.get("whitespace", [])):
            if not _slice(text, [start, end]).isspace() or not replacement.isspace():
                raise ValueError("Only whitespace can be restored")
            text = text[:start] + replacement + text[end:]
        if record.get("period"):
            text += "."
        cues = []
        for cue in record["cues"]:
            if isinstance(cue, str) and cue in TURNS:
                cues.append(cue)
            elif isinstance(cue, dict):
                cues.append(_slice(text, cue["lower"]).lower())
            else:
                cues.append(_slice(text, cue))
        subtasks.append(dict(subtask=text, key_objects_or_locations=cues))
    return validate(instruction, {"subtasks": subtasks})


def encode(instruction, target):
    """Keep only instruction coordinates and normalized turn actions in the portable index."""
    source = instruction.strip()
    tasks = validate(source, target)["subtasks"]
    records = []
    cursor = 0
    for task in tasks:
        text = task["subtask"]
        phrase = r"\s+".join(re.escape(part) for part in text.split())
        match = re.compile(phrase).search(source, cursor)
        record = {}
        if match is None and text.endswith("."):
            match = re.compile(phrase[:-2]).search(source, cursor)
            record["period"] = True
        if not match:
            raise ValueError("Subtask is not a contiguous instruction span")
        cursor = match.end()
        record["span"] = list(match.span())
        raw = match[0]
        for gap, replacement in zip(re.finditer(r"\s+", raw), re.findall(r"\s+", text)):
            if gap[0] != replacement:
                record.setdefault("whitespace", []).append([*gap.span(), replacement])
        cues = []
        for cue in task["key_objects_or_locations"]:
            if cue in TURNS:
                cues.append(cue)
                continue
            start = text.find(cue)
            if start >= 0:
                cues.append([start, start + len(cue)])
            else:
                literal = re.search(re.escape(cue), text, flags=re.IGNORECASE)
                if not literal or literal[0].lower() != cue:
                    raise ValueError("Checklist entry is not a literal instruction span")
                cues.append({"lower": list(literal.span())})
        record["cues"] = cues
        records.append(record)
    if decode(source, records)["subtasks"] != tasks:
        raise ValueError("Lossy decomposition encoding")
    return records


def sample_path(root, task, split, episode_id):
    """Resolve a cache root, a split directory or its samples directory."""
    label = f"{task}_{split}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(episode_id)) or not re.fullmatch(
        r"[A-Za-z0-9_-]+", label
    ):
        raise ValueError("Invalid split or episode identifier")
    if root.name != "samples":
        if root.name != label:
            root = root / label
        root = root / "samples"
    return root / f"ep_{episode_id}.jsonl"


def write_json(path, obj):
    """Publish complete files atomically, even with concurrent cache builders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    temp = Path(handle.name)
    try:
        with handle:
            json.dump(obj, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_sample(path, instruction, episode_id=None):
    """Read only a matching text annotation, ignoring other rows in mixed JSONL files."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("sample_type") != "instruction_decomposition":
                continue
            if episode_id is not None and str(row.get("episode_id")) != str(episode_id):
                continue
            if str(row.get("instruction", "")).strip() != instruction.strip():
                continue
            return validate(instruction, row.get("target"))
    raise ValueError(f"No matching instruction decomposition in {path}")


class DecompositionCache:
    """The packaged index is read-only. Explicit caches replace it for the entire run."""

    def __init__(self, path=None):
        self.path = Path(path) if path else REVIEWED
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.entries = None
        if self.path.is_file() and self.path.suffix == ".json":
            index = json.loads(self.path.read_text(encoding="utf-8"))
            if index.get("format") != "instruction-spans-v1":
                raise ValueError("Unknown instruction span format")
            self.entries = index["entries"]

    def read(self, instruction, *, task="r2r", split="val_unseen", episode_id=None):
        key = text_key(instruction)
        if self.entries is not None:
            if key in self.entries:
                return decode(instruction, self.entries[key])
        elif self.path.is_file():
            return read_sample(self.path, instruction, episode_id)
        else:
            if episode_id is not None:
                sample = sample_path(self.path, task, split, episode_id)
                if sample.is_file():
                    return read_sample(sample, instruction, episode_id)
            standalone = self.path / "instructions" / f"{key}.jsonl"
            if standalone.is_file():
                return read_sample(standalone, instruction)
        raise FileNotFoundError(
            f"Missing instruction decomposition (episode {episode_id}, text {key[:12]}). "
            "Run python -m groundingvln.decompose generate and pass --decomposition-cache, "
            "or explicitly disable decomposition with --no-decompose."
        )


def for_policy(instruction, target, executor):
    """Enrich an RTAB-Map checklist once, without altering the persisted annotation."""
    if target is not None and executor == "rtabmap":
        return preserve_landmark_reference_cues(instruction, target)
    return target


def add_cache_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--decomposition-cache",
        type=Path,
        help="Reviewed span index, sample JSONL or cache directory",
    )
    group.add_argument("--no-decompose", action="store_true", help="Skip instruction decomposition")
