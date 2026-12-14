import math

import numpy as np
import torch


def scalar(value):
    number = float(value)
    return number if math.isfinite(number) else str(number)


def sample(tensor, limit=1024):
    data = tensor.detach().cpu()
    if data.ndim == 2:
        side = math.isqrt(limit)
        rows = np.linspace(0, data.shape[0] - 1, min(side, data.shape[0]), dtype=int)
        cols = np.linspace(0, data.shape[1] - 1, min(side, data.shape[1]), dtype=int)
        values = data[torch.from_numpy(rows)[:, None], torch.from_numpy(cols)[None, :]]
    else:
        rows = np.array([0])
        cols = np.linspace(0, data.numel() - 1, min(limit, data.numel()), dtype=int)
        values = data.reshape(-1)[torch.from_numpy(cols)][None, :]
    return {"rows": rows.tolist(), "cols": cols.tolist(),
            "values": [[scalar(value) for value in row] for row in values.to(torch.float32).tolist()],
            "represented": values.numel(), "total": data.numel(),
            "method": "Muestreo uniforme por índice", "provenance": "REAL"}


def statistics(tensor):
    data = tensor.detach().reshape(-1).cpu().numpy()
    finite_count = nan = inf = near = 0
    summed = squared = l1 = 0.0
    low, high = math.inf, -math.inf
    for chunk in np.array_split(data, max(1, math.ceil(len(data) / 1_000_000))):
        nan += int(np.isnan(chunk).sum())
        inf += int(np.isinf(chunk).sum())
        valid = chunk[np.isfinite(chunk)].astype(np.float64)
        if len(valid):
            finite_count += len(valid)
            low, high = min(low, float(valid.min())), max(high, float(valid.max()))
            summed += float(valid.sum())
            squared += float(np.square(valid).sum())
            l1 += float(np.abs(valid).sum())
            near += int((np.abs(valid) <= 1e-6).sum())
    mean = summed / finite_count if finite_count else None
    indices = np.linspace(0, len(data) - 1, min(65_536, len(data)), dtype=int)
    selected = data[indices]
    selected = selected[np.isfinite(selected)]
    histogram = np.histogram(selected, bins=32) if len(selected) else (np.zeros(32), np.zeros(33))
    return {"min": low if finite_count else None, "max": high if finite_count else None,
            "mean": mean, "std": math.sqrt(max(0, squared / finite_count - mean ** 2)) if finite_count else None,
            "l1": l1, "l2": math.sqrt(squared), "nan": nan, "inf": inf,
            "near_zero": near, "near_zero_threshold": 1e-6, "finite": finite_count,
            "percentiles": dict(zip(["1", "5", "50", "95", "99"], np.percentile(selected, [1, 5, 50, 95, 99]).tolist())) if len(selected) else {},
            "histogram": {"counts": histogram[0].tolist(), "edges": histogram[1].tolist()},
            "distribution_sample": len(selected), "provenance": "DERIVED"}


def coordinate(tensor, indices):
    if len(indices) != tensor.ndim or any(index < 0 or index >= dimension
                                          for index, dimension in zip(indices, tensor.shape)):
        raise ValueError("Coordenadas fuera de rango o rango incompatible.")
    return {"coordinate": indices, "value": scalar(tensor[tuple(indices)].item()), "provenance": "REAL"}
