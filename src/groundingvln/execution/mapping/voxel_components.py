"""Voxel connectivity with the original depth-first traversal order."""

import operator

import numpy as np
from numba import njit


@njit(cache=True)
def _traverse(keys, seeds, members, starts, neighbor_range, min_points):
    lookup = {(keys[i, 0], keys[i, 1], keys[i, 2]): i for i in range(len(keys))}
    visited = np.zeros(len(keys), dtype=np.bool_)
    queue = np.empty(len(keys), dtype=np.int64)
    ordered = np.empty(len(members), dtype=np.int64)
    boundaries = np.empty(len(keys) + 1, dtype=np.int64)
    boundaries[0] = 0
    written = 0
    cluster_count = 0
    for seed in seeds:
        if visited[seed]:
            continue
        before = written
        queue[0] = seed
        size = 1
        visited[seed] = True
        while size:
            size -= 1
            current = queue[size]
            for index in range(starts[current], starts[current + 1]):
                ordered[written] = members[index]
                written += 1
            for dx in range(-neighbor_range, neighbor_range + 1):
                for dy in range(-neighbor_range, neighbor_range + 1):
                    for dz in range(-neighbor_range, neighbor_range + 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        neighbor = (
                            keys[current, 0] + dx,
                            keys[current, 1] + dy,
                            keys[current, 2] + dz,
                        )
                        if neighbor not in lookup:
                            continue
                        index = lookup[neighbor]
                        if not visited[index]:
                            visited[index] = True
                            queue[size] = index
                            size += 1
        if written - before >= min_points:
            cluster_count += 1
            boundaries[cluster_count] = written
        else:
            written = before
    return ordered[:written], boundaries[: cluster_count + 1]


def voxel_connected_components(points, voxel, min_points, neighbor_range=1):
    """Return original point indices in seed, DFS and bucket insertion order."""
    if points is None or points.shape[0] == 0:
        return []
    voxels = np.floor(points / voxel).astype(np.int32)
    keys, first, inverse, counts = np.unique(
        voxels, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    members = np.argsort(inverse, kind="stable").astype(np.int64)
    starts = np.r_[0, np.cumsum(counts)].astype(np.int64)
    ordered, boundaries = _traverse(
        keys.astype(np.int64),
        np.argsort(first),
        members,
        starts,
        operator.index(neighbor_range),
        int(min_points),
    )
    return [ordered[start:end].copy() for start, end in zip(boundaries[:-1], boundaries[1:])]
