"""Stack PNG or JPG slices into a NIfTI volume for a 3D preview.

Pictures carry no pixel size, slice gap or orientation. The user types the first two and the
orientation is assumed, so the header is marked and every such case is flagged for review.
"""

from __future__ import annotations

import io
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

MARK = "VoxTrust: built from pictures"  # written to the NIfTI description field
MIN_SLICES = 4
MAX_SLICES = 40
MAX_SIDE = 1024
MIN_SIDE = 64


class PictureError(ValueError):
    """The message is shown to the user."""


def _grey(content: bytes, number: int) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(content), formats=["PNG", "JPEG"]) as image:
            if not all(MIN_SIDE <= side <= MAX_SIDE for side in image.size):
                raise PictureError(
                    f"Picture {number} must be {MIN_SIDE} to {MAX_SIDE} pixels on each side"
                )
            # convert("L") would clip a 16-bit PNG to white.
            return np.array(image if image.mode.startswith("I") else image.convert("L"))
    except PictureError:
        raise
    except Exception as error:
        raise PictureError(f"Picture {number} is not a readable PNG or JPG") from error


def stack(pictures: list[bytes], pixel_mm: float, gap_mm: float, out_path: Path) -> None:
    """`pictures` are in slice order, from the tip of the heart to its base."""
    if not MIN_SLICES <= len(pictures) <= MAX_SLICES:
        raise PictureError(f"Choose {MIN_SLICES} to {MAX_SLICES} pictures, one per slice")
    slices = [_grey(content, number) for number, content in enumerate(pictures, start=1)]
    if len({s.shape for s in slices}) > 1:
        raise PictureError("The pictures must all be the same size")

    data = np.stack([s.T for s in slices], axis=-1).astype(np.int32)
    data = data.astype(np.int16 if data.max() <= np.iinfo(np.int16).max else np.int32)
    # Assumed: the picture's right is the patient's left, its bottom is the patient's back.
    affine = np.diag([-pixel_mm, -pixel_mm, gap_mm, 1.0])
    image = nib.Nifti1Image(data, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    image.header.set_xyzt_units("mm")
    image.header["descrip"] = MARK.encode()
    nib.save(image, out_path)
