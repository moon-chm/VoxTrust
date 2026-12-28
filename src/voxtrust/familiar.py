"""Gate 2: does this scan look like the scans the model was trained on?

Simple image statistics and their distance from the training scans (Mahalanobis). The reference
comes from training patients and the cut-off from validation patients; test patients are not used.
It catches inputs that are plainly different. It cannot confirm that a scan is a heart MRI, and a
scan that passes can still be segmented badly.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

CUTOFF_QUANTILE = 0.975
SHRINKAGE = 0.1
FEATURES = (
    "p10", "p25", "p50", "p75", "p90", "mean", "spread", "dark_share", "edges", "fine_detail",
    "slice_change", "in_plane_mm", "slice_mm", "width_mm", "height_mm", "slices",
)  # fmt: skip


def features(image: nib.Nifti1Image) -> np.ndarray:
    """Intensities are divided by the 99th percentile, because MRI has no fixed unit."""
    data = np.asarray(image.dataobj, dtype=np.float32)
    spacing = [float(s) for s in image.header.get_zooms()[:3]]
    top = float(np.percentile(data, 99)) or float(data.max()) or 1.0
    scaled = np.clip(data / top, 0, 2)
    edges = np.hypot(ndimage.sobel(scaled, 0), ndimage.sobel(scaled, 1))
    detail = scaled - ndimage.uniform_filter(scaled, size=(3, 3, 1))
    between = np.abs(np.diff(scaled, axis=2)).mean() if scaled.shape[2] > 1 else 0.0
    return np.array(
        [
            *np.percentile(scaled, [10, 25, 50, 75, 90]),
            scaled.mean(),
            scaled.std(),
            (scaled < 0.05).mean(),
            edges.mean(),
            np.median(np.abs(detail)),
            between,
            spacing[0],
            spacing[2],
            data.shape[0] * spacing[0],
            data.shape[1] * spacing[1],
            data.shape[2],
        ],
        dtype=float,
    )


def fit(reference: np.ndarray, held_out: np.ndarray) -> dict:
    """`reference`: features of training scans. `held_out`: of validation scans, for the cut-off."""
    if len(reference) <= len(FEATURES) or not len(held_out):
        raise ValueError("Too few scans to describe what is usual")
    mean = reference.mean(axis=0)
    spread = reference.std(axis=0)
    spread[spread == 0] = 1.0
    standard = (reference - mean) / spread
    covariance = np.cov(standard, rowvar=False)
    covariance = (1 - SHRINKAGE) * covariance + SHRINKAGE * np.eye(len(FEATURES))
    model = {
        "features": list(FEATURES),
        "mean": mean.tolist(),
        "spread": spread.tolist(),
        "precision": np.linalg.inv(covariance).tolist(),
        "reference_scans": len(reference),
        "held_out_scans": len(held_out),
    }
    model["cutoff"] = float(
        np.quantile([distance(model, row) for row in held_out], CUTOFF_QUANTILE)
    )
    return model


def distance(model: dict, values: np.ndarray) -> float:
    if model["features"] != list(FEATURES):
        raise ValueError("The familiarity file was made by another version; fit it again")
    standard = (values - np.array(model["mean"])) / np.array(model["spread"])
    return float(np.sqrt(standard @ np.array(model["precision"]) @ standard))


def fit_from_prepared(prepared: Path, out_path: Path) -> dict:
    """Use the training and validation scans already converted by `prepare`."""
    images = next((prepared / "raw").glob("Dataset*/imagesTr"))
    splits = next((prepared / "preprocessed").glob("Dataset*/splits_final.json"))
    fold = json.loads(splits.read_text(encoding="utf-8"))[0]
    sets = [
        np.stack([features(nib.load(images / f"{name}_0000.nii.gz")) for name in fold[part]])
        for part in ("train", "val")
    ]
    model = fit(*sets)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(model), encoding="utf-8")
    return model
