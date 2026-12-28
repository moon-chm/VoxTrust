"""NIfTI loading with gate 1 input checks.

nibabel repairs some broken header values while loading (a zero voxel spacing becomes 1 mm), so
geometry is checked against the raw header first. Nothing is ever filled with a default.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from voxtrust.pictures import MARK
from voxtrust.report import Report, Status

# Provisional limits for short-axis cine cardiac MRI. Replace with ranges measured on the training
# split once the data is available.
IN_PLANE_RANGE_MM = (0.5, 2.5)
SLICE_RANGE_MM = (5.0, 16.0)
MIN_IN_PLANE_VOXELS = 64
MIN_SLICES = 4
AFFINE_TOLERANCE_MM = 0.01

NOT_CHECKED = [
    "modality, body part and sequence (NIfTI does not record them reliably)",
    "left-right flips written consistently into the header",
    "DICOM slice positions (only NIfTI is supported)",
]


@dataclass
class LoadResult:
    report: Report
    image: nib.Nifti1Image | None = None  # 3D; None whenever the case is refused


def load_case(path: str | Path, frame: int | None = None, units_mm: bool = False) -> LoadResult:
    """Load one 3D volume. A 4D cine file needs an explicit frame index.

    `units_mm`: the caller knows this data is in millimetres. It only covers a file that records
    no unit; a file that records another unit is still refused.
    """
    path = Path(path)
    report = Report(not_checked=list(NOT_CHECKED))

    header = read_raw_header(path, report)
    if header is None:
        return LoadResult(report)
    _check_header(header, report, units_mm)
    if report.status is Status.REFUSE:
        return LoadResult(report)

    try:
        image = nib.load(path)
        image = _select_frame(image, frame, report)
        if image is None:
            return LoadResult(report)
        data = np.asanyarray(image.dataobj)
    except Exception as error:  # any read failure means the file cannot be trusted
        report.refuse("unreadable", f"Could not read voxel data: {error}")
        return LoadResult(report)

    _check_voxels(data, report)
    if report.status is Status.REFUSE:
        return LoadResult(report)
    # Read into memory once so later steps see exactly the voxels that were checked.
    return LoadResult(report, image.__class__(data, image.affine, image.header))


def read_raw_header(path: Path, report: Report) -> nib.Nifti1Header | None:
    name = path.name.lower()
    if not name.endswith((".nii", ".nii.gz")):
        report.refuse("format", "Only .nii and .nii.gz files are supported")
        return None
    opener = gzip.open if name.endswith(".gz") else open
    try:
        with opener(path, "rb") as stream:
            header = nib.Nifti1Header.from_fileobj(stream, check=False)
    except Exception as error:
        report.refuse("unreadable", f"Could not read the header: {error}")
        return None
    if int(header["sizeof_hdr"]) != 348:
        report.refuse("format", "Not a NIfTI-1 header")
        return None
    return header


def _check_header(header: nib.Nifti1Header, report: Report, units_mm: bool) -> None:
    ndim = int(header["dim"][0])
    if ndim not in (3, 4):
        report.refuse("dimensions", f"Expected a 3D or 4D image, got {ndim}D")
        return

    spacing = np.array(header["pixdim"][1:4], dtype=float)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        report.refuse("spacing_missing", f"Voxel spacing is missing or invalid: {spacing.tolist()}")
        return

    qcode, scode = int(header["qform_code"]), int(header["sform_code"])
    if qcode == 0 and scode == 0:
        report.refuse("orientation_missing", "Neither qform nor sform is set")
        return
    try:
        qform = header.get_qform() if qcode else None
        sform = header.get_sform() if scode else None
    except Exception as error:
        report.refuse("orientation_invalid", f"Orientation cannot be decoded: {error}")
        return
    if (
        qform is not None
        and sform is not None
        and not np.allclose(qform, sform, atol=AFFINE_TOLERANCE_MM)
    ):
        report.refuse("orientation_conflict", "qform and sform disagree")
        return

    affine = sform if sform is not None else qform
    linear = affine[:3, :3]
    if not np.all(np.isfinite(affine)) or np.isclose(np.linalg.det(linear), 0):
        report.refuse("orientation_invalid", "Affine is not finite or not invertible")
        return
    if not np.allclose(np.linalg.norm(linear, axis=0), spacing, atol=AFFINE_TOLERANCE_MM):
        report.refuse("spacing_conflict", "Affine and header voxel spacing disagree")
        return

    if header["descrip"].item().startswith(MARK.encode()):
        report.review("from_pictures", "Built from pictures; pixel size and slice gap are as typed")

    units = header.get_xyzt_units()[0]
    if units not in ("mm", "unknown"):
        report.refuse("units", f"Spatial unit is '{units}', expected millimetres")
        return
    if units == "unknown" and not units_mm:
        report.review("units_unknown", "Spatial unit not recorded; millimetres assumed")

    if np.allclose(spacing, 1.0):
        report.review("spacing_suspicious", "Spacing is exactly 1x1x1 mm, a common placeholder")
    low, high = IN_PLANE_RANGE_MM
    if np.any(spacing[:2] < low) or np.any(spacing[:2] > high):
        report.review("in_plane_spacing", f"In-plane spacing {spacing[:2].tolist()} mm is unusual")
    low, high = SLICE_RANGE_MM
    if not low <= spacing[2] <= high:
        report.review("slice_spacing", f"Slice spacing {spacing[2]:g} mm is unusual")


def _select_frame(
    image: nib.Nifti1Image, frame: int | None, report: Report
) -> nib.Nifti1Image | None:
    if image.ndim == 3:
        if frame is not None:
            report.refuse("frame", "A frame index was given for a 3D image")
            return None
        return image
    count = image.shape[3]
    if frame is None:
        report.refuse("frame", f"4D image with {count} frames: choose one with --frame")
        return None
    if not 0 <= frame < count:
        report.refuse("frame", f"Frame {frame} is outside 0..{count - 1}")
        return None
    return image.slicer[..., frame]


def _check_voxels(data: np.ndarray, report: Report) -> None:
    if not np.issubdtype(data.dtype, np.integer) and not np.issubdtype(data.dtype, np.floating):
        report.refuse("data_type", f"Unsupported voxel type {data.dtype}")
        return
    if min(data.shape[:2]) < MIN_IN_PLANE_VOXELS or data.shape[2] < MIN_SLICES:
        report.refuse("too_small", f"Volume {data.shape} is too small")
        return
    if not np.all(np.isfinite(data)):
        report.refuse("non_finite", "Volume contains NaN or infinite values")
        return
    if data.min() == data.max():
        report.refuse("constant", "Volume has a single intensity value")
        return

    flat = [z for z in range(data.shape[2]) if data[..., z].min() == data[..., z].max()]
    if any(0 < z < data.shape[2] - 1 for z in flat):
        report.refuse("blank_slice", f"Blank slice inside the volume: {flat}")
    elif flat:
        report.review("blank_end_slice", f"Blank slice at the end of the volume: {flat}")
