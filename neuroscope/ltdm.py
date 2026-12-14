import itertools
from collections.abc import Callable

import numpy as np


def cosine(left, right):
    length = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.clip(np.dot(left, right) / length, -1, 1)) if length else None


def trajectory(values, additional: dict[str, Callable[[np.ndarray], list[float | None]]] | None = None):
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or not points.size or not np.isfinite(points).all():
        raise ValueError("La trayectoria necesita una matriz no vacía de estados finitos.")
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    cumulative = np.r_[0, np.cumsum(lengths)]
    result = []
    for i, vector in enumerate(points):
        direction = cosine(steps[i - 1], steps[i - 2]) if i >= 2 else None
        angle = float(np.arccos(direction)) if direction is not None else None
        result.append({"l2": float(np.linalg.norm(vector)), "cumulative_length": float(cumulative[i]),
                       "step_norm": float(lengths[i - 1]) if i else None, "cos_dir": direction,
                       "turn_angle_rad": angle,
                       "turn_per_mean_step": angle / float(lengths[i - 2:i].mean()) if angle is not None else None})
    for name, metric in (additional or {}).items():
        if name in result[0]:
            raise ValueError(f"El nombre de métrica {name} ya está en uso.")
        values = metric(points)
        if len(values) != len(result):
            raise ValueError(f"La métrica {name} debe devolver un valor por estado.")
        for state, value in zip(result, values):
            state[name] = value
    return result


def joint_pca(series):
    data = np.concatenate(series).astype(np.float64)
    centered = data - data.mean(0)
    _, s, axes = np.linalg.svd(centered, full_matrices=False)
    k = min(3, len(s))
    coordinates = np.zeros((len(data), 3))
    coordinates[:, :k] = centered @ axes[:k].T
    ratio = np.zeros(3)
    total = np.dot(s, s)
    if total:
        ratio[:k] = s[:k] ** 2 / total
    split = np.cumsum([len(x) for x in series])[:-1]
    return [chunk.tolist() for chunk in np.split(coordinates, split)], ratio.tolist()


def compare(series):
    pairs = []
    for i, j in itertools.combinations(range(len(series)), 2):
        layers = []
        for left, right in zip(series[i], series[j]):
            sim = cosine(left, right)
            layers.append({"euclidean": float(np.linalg.norm(left - right)), "cosine_similarity": sim,
                           "cosine_distance": 1 - sim if sim is not None else None})
        pairs.append({"pair": [i, j], "layers": layers})
    return pairs
