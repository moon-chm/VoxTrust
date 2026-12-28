"""Synthetic volumes for tests. No patient data."""

from __future__ import annotations

import gzip
from pathlib import Path

import nibabel as nib
import numpy as np

SPACING = (1.25, 1.25, 8.0)


def make_data(shape=(96, 96, 10)) -> np.ndarray:
    return np.random.default_rng(0).integers(1, 1000, size=shape).astype(np.int16)


def make_image(data=None, spacing=SPACING, units="mm") -> nib.Nifti1Image:
    affine = np.diag([*spacing, 1.0])
    image = nib.Nifti1Image(make_data() if data is None else data, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    if units:
        image.header.set_xyzt_units(units)
    return image


def save(image: nib.Nifti1Image, path: Path) -> Path:
    nib.save(image, path)
    return path


def patch_header(path: Path, **changes) -> Path:
    """Overwrite raw header fields, bypassing the repairs nibabel makes when saving."""
    raw = gzip.decompress(path.read_bytes())
    header = nib.Nifti1Header(raw[:348], check=False)
    for name, value in changes.items():
        header[name] = value
    path.write_bytes(gzip.compress(header.binaryblock + raw[348:]))
    return path
