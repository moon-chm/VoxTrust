"""Gate 3: rules a heart mask normally obeys.

Disease can break them, so they ask for review and never change the mask. Thresholds are
provisional until measured on expert masks of the calibration split.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from voxtrust.reconstruct import LABELS
from voxtrust.report import Report

BLOOD_POOL, MYOCARDIUM = 1, 2
SECOND_PIECE_RATIO = 0.1  # a second piece this large relative to the largest is suspicious
OPEN_BORDER_FRACTION = 0.2
AREA_JUMP_RATIO = 3.0


def check_anatomy(mask: np.ndarray, report: Report) -> None:
    """Slices are the third axis. The first and last slice of a structure are allowed to differ."""
    for label, name in LABELS.items():
        binary = mask == label
        present = np.flatnonzero(binary.any(axis=(0, 1)))
        if present.size == 0:
            report.review("structure_missing", f"The model found no {name}")
            continue

        gaps = sorted(set(range(present[0], present[-1] + 1)) - set(present.tolist()))
        if gaps:
            report.review("slice_gap", f"{name} is missing on slices {gaps} between others")

        pieces, count = ndimage.label(binary, structure=np.ones((3, 3, 3)))
        if count > 1:
            sizes = np.sort(np.bincount(pieces.ravel())[1:])[::-1]
            if sizes[1] > SECOND_PIECE_RATIO * sizes[0]:
                report.review("split_structure", f"{name} is split into separate pieces")

        areas = binary.sum(axis=(0, 1))[present[1:-1]].astype(float)
        if areas.size > 1:
            ratio = np.maximum(areas[1:], areas[:-1]) / np.maximum(
                np.minimum(areas[1:], areas[:-1]), 1
            )
            if ratio.max() > AREA_JUMP_RATIO:
                report.review("area_jump", f"{name} area changes sharply between slices")

    _check_enclosure(mask, report)


def _check_enclosure(mask: np.ndarray, report: Report) -> None:
    pool_slices = np.flatnonzero((mask == BLOOD_POOL).any(axis=(0, 1)))
    open_slices = []
    for z in pool_slices[1:-1]:
        plane = mask[..., z]
        pool = plane == BLOOD_POOL
        border = ndimage.binary_dilation(pool) & ~pool
        if border.any() and np.mean(plane[border] != MYOCARDIUM) > OPEN_BORDER_FRACTION:
            open_slices.append(int(z))
    if open_slices:
        report.review(
            "open_myocardium",
            f"Myocardium does not surround the LV blood pool on slices {open_slices}",
        )
