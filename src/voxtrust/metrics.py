"""Segmentation metrics against an expert mask. A value that cannot be computed stays None."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import torch
from monai.metrics import compute_dice, compute_hausdorff_distance, compute_surface_dice

from voxtrust.reconstruct import volume_ml

NSD_TOLERANCE_MM = 2.0  # provisional
LIBRARY = f"monai {version('monai')}"


@dataclass(frozen=True)
class StructureScore:
    dice: float | None
    hd95_mm: float | None
    nsd: float | None
    volume_ml: float
    truth_ml: float
    note: str = ""  # "", "missed", "spurious" or "absent"

    @property
    def volume_error_ml(self) -> float:
        return self.volume_ml - self.truth_ml


def score(
    prediction: np.ndarray, truth: np.ndarray, affine: np.ndarray, label: int
) -> StructureScore:
    if prediction.shape != truth.shape:
        raise ValueError(f"Shapes differ: {prediction.shape} and {truth.shape}")
    found, expected = prediction == label, truth == label
    volumes = volume_ml(prediction, affine, label), volume_ml(truth, affine, label)
    if not expected.any():
        note = "spurious" if found.any() else "absent"
        return StructureScore(0.0 if found.any() else None, None, None, *volumes, note)
    if not found.any():
        return StructureScore(0.0, None, 0.0, *volumes, "missed")

    spacing = [float(s) for s in np.linalg.norm(affine[:3, :3], axis=0)]
    a, b = (torch.from_numpy(mask.copy())[None, None] for mask in (found, expected))
    dice = compute_dice(a.float(), b.float())
    hd95 = compute_hausdorff_distance(
        a.float(), b.float(), include_background=True, percentile=95, spacing=spacing
    )
    nsd = compute_surface_dice(
        a.float(),
        b.float(),
        class_thresholds=[NSD_TOLERANCE_MM],
        include_background=True,
        spacing=spacing,
    )
    return StructureScore(float(dice), float(hd95), float(nsd), *volumes)


def bootstrap_interval(
    values: list[float], confidence: float = 0.95, samples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap interval. Pass one value per patient."""
    data = np.asarray(values, dtype=float)
    if len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("Need at least two finite values")
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), (samples, len(data)))].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(data.mean()), float(low), float(high)
