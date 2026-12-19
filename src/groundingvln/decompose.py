"""Prepare instruction decompositions offline using a dedicated chat API or reviewed spans."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from itertools import islice
from pathlib import Path
from urllib import error, request
from urllib.parse import urlsplit

from groundingvln.common.annotation import DecompositionAnnotator
from groundingvln.common.cache import (
    DecompositionCache,
    encode,
    read_sample,
    sample_path,
    text_key,
    write_json,
)
from groundingvln.evaluate import read_json
from groundingvln.evaluation.rxr import filter_rxr_episodes


def complete(args, prompt):
    """Send a text-only request to the independently configured decomposition service."""
    if not args.base_url or not args.model:
        raise ValueError(
            "Configure GROUNDINGVLN_DECOMPOSITION_BASE_URL and GROUNDINGVLN_DECOMPOSITION_MODEL"
        )
    url = args.base_url.rstrip("/")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
    ):
        raise ValueError("Use an HTTP(S) API base URL without credentials or query parameters")
    key = os.environ.get(args.api_key_env)
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
    }
    query = request.Request(url + "/chat/completions", json.dumps(payload).encode(), headers)
    if key:
        query.add_unredirected_header("Authorization", "Bearer " + key)
    for attempt in range(args.attempts):
        try:
            with request.urlopen(query, timeout=args.timeout) as response:
                reply = json.load(response)
            try:
                content = reply["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(
                    "Expected a Chat Completions response with message content"
                ) from exc
            return content if isinstance(content, str) else ""
        except error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt + 1 == args.attempts:
                raise RuntimeError(f"Decomposition API returned HTTP {exc.code}") from exc
        except (error.URLError, TimeoutError):
            if attempt + 1 == args.attempts:
                raise
        time.sleep(min(2**attempt, 5))


def input_rows(args):
    """Discard all episode fields except identity, language and instruction text."""
    if args.instruction is not None:
        if args.indices or args.language != "*":
            raise ValueError("Index and language filters require --dataset")
        return [(None, args.instruction)]
    episodes = read_json(args.dataset)["episodes"]
    indices = list(range(len(episodes))) if args.indices is None else args.indices
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(episodes) for i in indices):
        raise ValueError("Select distinct zero-based indices in the dataset")
    if args.language != "*" and args.task != "rxr":
        raise ValueError("--language requires --task rxr")
    rows = []
    ids = set()
    for i in indices:
        ep = episodes[i]
        if args.task == "rxr" and not filter_rxr_episodes([ep], args.language):
            continue
        eid = ep.get("episode_id", ep.get("episodeId", ep.get("id")))
        if eid is None or str(eid) in ids:
            raise ValueError(f"Missing or duplicate episode ID at index {i}")
        ids.add(str(eid))
        rows.append((eid, ep["instruction"]["instruction_text"]))
    if not rows:
        raise ValueError("Empty episode selection")
    return rows


def prepare_one(args, source, row):
    eid, instruction = row
    key = text_key(instruction)
    path = (
        args.output / "instructions" / f"{key}.jsonl"
        if eid is None
        else sample_path(args.output, args.task, args.split, eid)
    )
    if path.exists():
        read_sample(path, instruction, eid)
        return "reused"
    if source is not None:
        target = source.read(instruction, task=args.task, split=args.split, episode_id=eid)
    else:
        try:
            target = DecompositionAnnotator(instruction, partial(complete, args)).annotate(
                args.attempts
            )
        except ValueError as exc:
            raise ValueError(f"Cannot cache instruction {key[:12]} (episode {eid}): {exc}") from exc
    # The cache holds no model reasoning, request metadata, poses or visual inputs.
    sample = {
        "sample_type": "instruction_decomposition",
        "episode_id": eid,
        "instruction": instruction,
        "target": {"subtasks": target["subtasks"]},
    }
    try:
        write_json(path, sample)
    except FileExistsError:
        read_sample(path, instruction, eid)
        return "reused"
    return "written"


def pack(args, rows):
    if args.output.suffix != ".json":
        raise ValueError("Use a .json file for the portable index")
    source = DecompositionCache(args.source)
    entries = {}
    for eid, text in rows:
        target = source.read(text, task=args.task, split=args.split, episode_id=eid)
        record = encode(text, target)
        if entries.setdefault(text_key(text), record) != record:
            raise ValueError("Two different annotations use the same instruction")
    write_json(
        args.output, {"format": "instruction-spans-v1", "entries": dict(sorted(entries.items()))}
    )
    return {"instructions": len(entries)}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode, help_text in [
        ("generate", "Call a dedicated text model API"),
        ("export", "Materialize the packaged annotations without a model"),
        ("pack", "Compile reviewed JSONL files into a portable index"),
    ]:
        sub = commands.add_parser(mode, help=help_text)
        data = sub.add_mutually_exclusive_group(required=True)
        data.add_argument("--dataset", type=Path)
        data.add_argument("--instruction")
        sub.add_argument("--task", choices=("r2r", "rxr"), default="r2r")
        sub.add_argument("--split", default="val_unseen")
        sub.add_argument("--indices", nargs="+", type=int)
        sub.add_argument("--language", default="*")
        sub.add_argument("--output", type=Path, required=True)
        if mode == "pack":
            sub.add_argument("--source", type=Path, required=True)
        else:
            sub.add_argument("--workers", type=int, default=1)
        if mode == "generate":
            sub.add_argument("--base-url", default=os.getenv("GROUNDINGVLN_DECOMPOSITION_BASE_URL"))
            sub.add_argument("--model", default=os.getenv("GROUNDINGVLN_DECOMPOSITION_MODEL"))
            sub.add_argument("--api-key-env", default="GROUNDINGVLN_DECOMPOSITION_API_KEY")
            sub.add_argument("--attempts", type=int, default=3)
            sub.add_argument("--max-tokens", type=int, default=2048)
            sub.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args(argv)
    if any(getattr(args, k, 1) < 1 for k in ("workers", "attempts", "max_tokens", "timeout")):
        parser.error("Worker, retry, token and timeout values must be positive")
    return args


def prepare(args, rows):
    """Keep at most one request per worker in flight and stop scheduling on failure."""
    source = DecompositionCache() if args.command == "export" else None
    result = {"written": 0, "reused": 0}
    remaining = iter(rows)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        pending = set()
        while True:
            for row in islice(remaining, args.workers - len(pending)):
                pending.add(workers.submit(prepare_one, args, source, row))
            if not pending:
                return result
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result[future.result()] += 1


def main(argv=None):
    args = arguments(argv)
    rows = input_rows(args)
    result = pack(args, rows) if args.command == "pack" else prepare(args, rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
