"""Turn a label mask into surface meshes and volumes, in the scan's world coordinates (mm)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from skimage.measure import marching_cubes

LABELS = {1: "lv_blood_pool", 2: "lv_myocardium", 3: "rv"}


class GeometryError(ValueError):
    """The mask does not sit on the same grid as the image."""


def as_labels(values: np.ndarray) -> np.ndarray:
    """Mask values as integer labels.

    Some files store 1 as 1.00000002 through their scaling factor, so tiny errors are rounded.
    Anything else is rejected rather than rounded to the nearest label.
    """
    rounded = np.rint(values)
    if (
        not np.allclose(values, rounded, rtol=0, atol=1e-3)
        or not np.isin(rounded, [0, *LABELS]).all()
    ):
        raise GeometryError(f"Mask values are not the labels {sorted(LABELS)} and background")
    return rounded.astype(np.uint8)


def check_alignment(image: nib.Nifti1Image, mask: nib.Nifti1Image) -> None:
    if image.shape != mask.shape:
        raise GeometryError(f"Mask shape {mask.shape} differs from image shape {image.shape}")
    if not np.allclose(image.affine, mask.affine, atol=0.01):
        raise GeometryError("Mask affine differs from image affine")


def volume_ml(mask: np.ndarray, affine: np.ndarray, label: int) -> float:
    voxel_mm3 = abs(np.linalg.det(affine[:3, :3]))
    return float(np.count_nonzero(mask == label) * voxel_mm3 / 1000.0)


def surface(
    mask: np.ndarray, affine: np.ndarray, label: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (vertices in mm, faces), or None if the label is absent. No smoothing is applied."""
    binary = mask == label
    if not binary.any():
        return None
    # Pad so that structures touching the edge still give a closed surface.
    vertices, faces, _, _ = marching_cubes(
        np.pad(binary, 1).astype(np.float32), level=0.5, gradient_direction="ascent"
    )
    vertices = nib.affines.apply_affine(affine, vertices - 1)
    if np.linalg.det(affine[:3, :3]) < 0:
        faces = faces[:, ::-1]  # a mirrored affine reverses the winding
    return vertices, faces


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = [f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in vertices]
    lines += [f"f {a} {b} {c}" for a, b, c in faces + 1]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
