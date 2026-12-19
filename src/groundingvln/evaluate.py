"""Evaluate the same grounded policy with either online mapping or simulator SPF."""

import argparse
import gzip
import hashlib
import json
import multiprocessing
import random
import signal
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

from groundingvln.common.cache import DecompositionCache, add_cache_options, for_policy
from groundingvln.evaluation.config import profile
from groundingvln.evaluation.metrics import summarize
from groundingvln.evaluation.rxr import filter_rxr_episodes
from groundingvln.services import add_model_options, model_server, odometry_server


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    parser.add_argument("--executor", choices=("rtabmap", "spf"), default="rtabmap")
    parser.add_argument("--config", type=Path, help="Override the executor YAML")
    parser.add_argument("--dataset", type=Path, required=True, help="VLN-CE JSON or JSON.GZ")
    parser.add_argument(
        "--reference", type=Path, help="Episode-ID to reference locations JSON or JSON.GZ for nDTW"
    )
    parser.add_argument(
        "--scenes", type=Path, required=True, help="Directory containing <scene>/<scene>.glb"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("r2r", "rxr"), default="r2r")
    parser.add_argument("--language", default="*", help="RxR language codes, comma separated")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--shard-index", type=int, default=0, help="Zero-based index of this evaluation shard"
    )
    parser.add_argument("--max-steps", type=int, default=150)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--indices", type=int, nargs="+", help="Zero-based indices in the input file"
    )
    group.add_argument("--sample", type=int)
    group.add_argument("--full", action="store_true")
    add_cache_options(parser)
    parser.add_argument("--split", default="val_unseen", help="Split name for per-episode caches")
    parser.add_argument("--primitive", action="store_true", help="Disable SPF action aggregation")
    parser.add_argument("--rtabmap-bin", default="rtabmap_rgbd_server")
    parser.add_argument("--rtabmap-lib", help="Library search path for the RTAB-Map service only")
    parser.add_argument(
        "--rtabmap-endpoint", help="Use an existing host:port instead of starting a server"
    )
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.workers < 1:
        parser.error("Use positive step and worker counts")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("Choose a shard index in [0, shard-count)")
    if args.primitive and args.executor != "spf":
        parser.error("--primitive requires --executor spf")
    if args.executor == "spf" and (args.rtabmap_endpoint or args.rtabmap_lib):
        parser.error("SPF cannot use an odometry service")
    if args.task != "rxr" and args.language != "*":
        parser.error("--language requires --task rxr")
    args.profile = profile(args.executor, args.config)
    return args


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def select(args):
    episodes = read_json(args.dataset)["episodes"]
    references = read_json(args.reference) if args.reference else None
    eligible = {
        i: ep
        for i, ep in enumerate(episodes)
        if args.task == "r2r" or filter_rxr_episodes([ep], args.language)
    }
    indices = list(eligible) if args.indices is None else args.indices
    if args.sample is not None:
        indices = random.Random(args.seed).sample(indices, args.sample)
    if not indices or len(set(indices)) != len(indices) or not set(indices).issubset(eligible):
        raise ValueError("Select distinct indices present in the requested split and language")
    if args.shard_count > len(indices):
        raise ValueError("More shards than selected episodes")
    # Tie every shard to the same ordered selection, including external references.
    digest = hashlib.sha256()
    cache = None if args.no_decompose else DecompositionCache(args.decomposition_cache)
    # Resolve the whole selection before launching workers. A shard with different
    # annotations must never be merged with the other shards of this selection.
    selected_indices = indices[args.shard_index :: args.shard_count]
    local_indices = set(selected_indices)
    targets = {}
    for index in indices:
        ep = eligible[index]
        digest.update(json.dumps([index, ep], sort_keys=True).encode())
        episode_id = ep.get("episode_id", ep.get("episodeId", ep.get("id")))
        if episode_id is None:
            raise ValueError(f"Missing episode identifier at index {index}")
        if cache is not None:
            instruction = ep["instruction"]["instruction_text"]
            target = cache.read(
                instruction, task=args.task, split=args.split, episode_id=episode_id
            )
            target = for_policy(instruction, target, args.executor)
            digest.update(json.dumps(target["subtasks"], sort_keys=True).encode())
            if index in local_indices:
                targets[index] = target
    if references is not None:
        digest.update(json.dumps(references, sort_keys=True).encode())
    args.selection_digest = digest.hexdigest()
    selected = []
    for i in selected_indices:
        ep = dict(eligible[i])
        ep["_decomposition"] = targets.get(i)
        if "episode_id" not in ep:
            ep["episode_id"] = ep.get("episodeId", ep.get("id"))
        if references is not None:
            ep["reference_path"] = references[str(ep["episode_id"])]["locations"]
            if not ep["reference_path"]:
                raise ValueError(f"Missing reference locations at index {i}")
        name = Path(ep["scene_id"]).stem
        scene = args.scenes / name / (name + ".glb")
        for path in (scene, scene.with_suffix(".navmesh")):
            if not path.is_file():
                raise FileNotFoundError(path)
        selected.append((i, ep, scene))
    return selected


def save(path, obj):
    def convert(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"Unsupported result field {type(value)}")

    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=convert, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_one(job):
    from groundingvln.evaluation.runner import evaluate_one

    return evaluate_one(job)


def parallel_results(pool, jobs, workers):
    """Save completed episodes promptly and limit queued work on interruption."""
    jobs = iter(jobs)
    running = {pool.submit(run_one, job) for _, job in zip(range(workers), jobs)}
    while running:
        ready, running = wait(running, return_when=FIRST_COMPLETED)
        for result in ready:
            yield result.result()
            job = next(jobs, None)
            if job is not None:
                running.add(pool.submit(run_one, job))


def main(argv=None):
    args = arguments(argv)
    episodes = select(args)
    indices = [i for i, _, _ in episodes]
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("Use a new or empty output directory")
    settings = {
        k: v
        for k, v in vars(args).items()
        if k
        in (
            "executor",
            "task",
            "split",
            "seed",
            "max_steps",
            "workers",
            "profile",
            "language",
            "model_name",
            "no_decompose",
            "primitive",
            "shard_count",
            "shard_index",
            "selection_digest",
        )
    }
    settings["decomposition"] = (
        "disabled"
        if args.no_decompose
        else "external_cache"
        if args.decomposition_cache
        else "reviewed"
    )
    save(args.output / "manifest.json", dict(settings, indices=indices))
    records = []
    with ExitStack() as stack:
        endpoint = stack.enter_context(odometry_server(args))
        url = stack.enter_context(model_server(args))
        jobs = ((args, i, ep, scene, url, endpoint) for i, ep, scene in episodes)
        if args.workers > 1:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
                )
            )
            results = parallel_results(pool, jobs, args.workers)
        else:
            results = map(run_one, jobs)
        for record in results:
            save(args.output / f"episode-{record['index']}.json", record)
            records.append(
                {
                    k: v
                    for k, v in record.items()
                    if k not in ("decisions", "planner", "odometry", "instruction")
                }
            )
            print(
                f"[{len(records)}/{len(indices)}] {record['index']} {record['termination']}",
                flush=True,
            )
    summary = summarize(records, indices)
    save(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
