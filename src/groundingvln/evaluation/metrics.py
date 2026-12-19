"""Recompute navigation metrics from a saved trajectory, without Habitat or a model."""

import math
from statistics import mean


def ndtw(points, reference, threshold):
    """Exact DTW on the recorded trajectory with consecutive stationary poses removed."""
    if not reference:
        return None
    previous = [0.0] + [math.inf] * len(reference)
    last = None
    for point in points:
        if last is not None and math.dist(point, last) <= 0.1:
            continue
        last = point
        row = [math.inf]
        for i, target in enumerate(reference, 1):
            row.append(math.dist(point, target) + min(previous[i], row[-1], previous[i - 1]))
        previous = row
    return math.exp(-previous[-1] / (len(reference) * threshold))


def score(record):
    trajectory = record["trajectory"]
    positions = [s["position"] for s in trajectory]
    path = sum(math.dist(x, y) for x, y in zip(positions, positions[1:]))
    distances = [s["distance_m"] for s in trajectory]
    threshold = record["threshold_m"]
    reached = distances[-1] < threshold
    success = reached and record["termination"] == "stop"
    shortest = record["shortest_m"]
    denom = max(shortest, path)
    alignment = ndtw(positions, record.get("reference_path"), threshold)
    return dict(
        ne=distances[-1],
        os=float(min(distances) < threshold),
        sr=float(success),
        spl=(shortest / denom if denom else 1.0) if success else 0.0,
        ndtw=alignment,
        sdtw=alignment * success if alignment is not None else None,
        path_m=path,
        goal_reached=reached,
    )


def summarize(records, expected):
    if (
        not records
        or len(records) != len(expected)
        or len(set(expected)) != len(expected)
        or {r["index"] for r in records} != set(expected)
    ):
        raise ValueError("Duplicate or missing episode indices")
    if len({r["executor"] for r in records}) != 1:
        raise ValueError("Do not pool metrics across executors")
    scores = [score(r) if r["termination"] != "error" else None for r in records]
    summary = dict(
        executor=records[0]["executor"],
        episodes=len(records),
        errors=scores.count(None),
        successes=sum(int(m["sr"]) for m in scores if m),
    )
    for key in ("sr", "spl", "os", "ne", "ndtw", "sdtw", "path_m"):
        values = [
            m[key] if m else (0.0 if key in ("sr", "spl", "os", "sdtw") else None) for m in scores
        ]
        summary[key] = mean(values) if None not in values else None
    return summary
