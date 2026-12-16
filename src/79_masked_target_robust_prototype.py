"""Prototype utilities required by the balanced masked-target self-training stage.

This is intentionally a small, dependency-only module: it exposes the feature
extraction, cosine-distance and robust-centre updates used by
``80_train_masked_prototype_selftrain.py``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def distances(features: torch.Tensor, centers: torch.Tensor, metric: str) -> torch.Tensor:
    if metric != "cosine":
        return torch.cdist(features, centers)
    return 1.0 - F.normalize(features, dim=1) @ F.normalize(centers, dim=1).T


def extract(model, values, mean, std, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    mean = np.asarray(mean, dtype=np.float32)[:, None]
    std = np.asarray(std, dtype=np.float32)[:, None]
    normalized = (np.asarray(values, dtype=np.float32) - mean) / std
    previous = model.training
    model.eval()
    parts: dict[str, list[torch.Tensor]] = {"z_signal": [], "z_reason": []}
    with torch.no_grad():
        for start in range(0, len(normalized), batch_size):
            signal = torch.from_numpy(normalized[start : start + batch_size]).to(device)
            output = model(signal)
            for key in parts:
                parts[key].append(output[key].detach())
    model.train(previous)
    return {key: torch.cat(value, dim=0) for key, value in parts.items()}


def select_feature(parts: dict[str, torch.Tensor], name: str, metric: str) -> torch.Tensor:
    feature = parts[name]
    return F.normalize(feature, dim=1) if metric == "cosine" else feature


def prototypes(features: torch.Tensor, labels) -> torch.Tensor:
    label_tensor = torch.as_tensor(labels, device=features.device, dtype=torch.long)
    count = int(label_tensor.max().item()) + 1
    centers = []
    for label in range(count):
        member = features[label_tensor == label]
        centers.append(member.mean(dim=0) if len(member) else features.mean(dim=0))
    return F.normalize(torch.stack(centers), dim=1)


def robust_adapt(initial: torch.Tensor, target: torch.Tensor, metric: str, iterations: int, anchor: float, keep_fraction: float) -> torch.Tensor:
    centers = initial.clone()
    for _ in range(iterations):
        assignment = distances(target, centers, metric).argmin(dim=1)
        updated = []
        for label, old in enumerate(centers):
            member = target[assignment == label]
            new = member.mean(dim=0) if len(member) else old
            updated.append(F.normalize(anchor * old + (1.0 - anchor) * new, dim=0))
        centers = torch.stack(updated)
    return centers
