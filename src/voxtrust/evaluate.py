"""Degrade one labelled case, segment every version and store one row per structure."""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import nibabel as nib
import numpy as np

from voxtrust import __version__
from voxtrust.degrade import DEGRADATIONS, LEVELS, degrade, shift_slices
from voxtrust.loader import load_case
from voxtrust.metrics import LIBRARY, score
from voxtrust.plausibility import check_anatomy
from voxtrust.reconstruct import LABELS, as_labels, check_alignment
from voxtrust.report import Report

# Takes (image_path, mask_path), writes the mask and returns model provenance.
Segmenter = Callable[[Path, Path], dict]

SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    source TEXT, source_sha256 TEXT, frame INTEGER, truth_sha256 TEXT,
    degradation TEXT, level INTEGER, seed INTEGER, model TEXT, revision TEXT, structure TEXT,
    dice REAL, hd95_mm REAL, nsd REAL, volume_ml REAL, truth_ml REAL, volume_error_ml REAL,
    note TEXT, gate_status TEXT, flags TEXT, metric_library TEXT, voxtrust_version TEXT,
    agreement REAL,  -- between ensemble members; empty for a single model
    PRIMARY KEY (source_sha256, frame, truth_sha256, degradation, level, seed, model, revision,
                 structure)
)
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_case(
    source: Path,
    truth_path: Path,
    db_path: Path,
    segmenter: Segmenter,
    frame: int | None = None,
    seed: int = 0,
    names: tuple[str, ...] = tuple(DEGRADATIONS),
    levels: tuple[int, ...] = LEVELS,
    progress: Callable[[str], None] = lambda _: None,
    done: dict | None = None,
    units_mm: bool = False,
) -> int:
    """Return the number of rows written. "clean" is stored as level 0.

    With `done` (the model's name and revision), versions already stored are skipped.
    """
    loaded = load_case(source, frame, units_mm)
    if loaded.image is None:
        raise ValueError(f"Input refused: {[f.message for f in loaded.report.findings]}")
    image = loaded.image

    truth_image = nib.load(truth_path)
    if truth_image.ndim == 4:
        if frame is None:
            raise ValueError("The truth mask is 4D: a frame is required")
        truth_image = truth_image.slicer[..., frame]
    check_alignment(image, truth_image)
    truth = as_labels(np.asanyarray(truth_image.dataobj))
    if not truth.any():
        raise ValueError("The truth mask is empty")

    data = np.asanyarray(image.dataobj)
    spacing = tuple(float(s) for s in image.header.get_zooms()[:3])
    source_hash, truth_hash = _sha256(source), _sha256(truth_path)
    cases = [("clean", 0)] + [(name, level) for name in names for level in levels]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with closing(sqlite3.connect(db_path)) as db, tempfile.TemporaryDirectory() as folder:
        db.execute(SCHEMA)
        if done:
            stored = set(
                db.execute(
                    "SELECT degradation, level FROM results WHERE source_sha256=? AND frame=?"
                    " AND truth_sha256=? AND seed=? AND model=? AND revision=?",
                    (source_hash, -1 if frame is None else frame, truth_hash, seed,
                     done["model"], done["revision"]),
                )
            )  # fmt: skip
            cases = [case for case in cases if case not in stored]
        for name, level in cases:
            progress(f"{name} {level}")
            if name == "clean":
                changed, shifts = data, None
            else:
                result = degrade(data, name, level, spacing, source_hash, seed)
                changed, shifts = result.image, result.slice_shifts
            expected = truth if shifts is None else shift_slices(truth, shifts)

            image_path = Path(folder) / "image.nii.gz"
            mask_path = Path(folder) / "mask.nii.gz"
            header = image.header.copy()
            header.set_data_dtype(changed.dtype)
            header.set_slope_inter(1, 0)
            nib.save(nib.Nifti1Image(changed, image.affine, header), image_path)

            gate = load_case(image_path, units_mm=units_mm).report.status
            model = segmenter(image_path, mask_path)
            mask_image = nib.load(mask_path)
            check_alignment(image, mask_image)
            prediction = np.array(mask_image.dataobj)  # a copy: the file is reused

            anatomy = Report()
            check_anatomy(prediction, anatomy)

            rows = []
            for label, structure in LABELS.items():
                s = score(prediction, expected, image.affine, label)
                rows.append((
                    source.name, source_hash, -1 if frame is None else frame, truth_hash,
                    name, level, seed, model.get("model", "unknown"), model.get("revision", ""),
                    structure, s.dice, s.hd95_mm, s.nsd, s.volume_ml, s.truth_ml,
                    s.volume_error_ml, s.note, str(gate), " ".join(sorted(anatomy.codes)), LIBRARY,
                    __version__, model.get("agreement", {}).get(structure),
                ))  # fmt: skip
            placeholders = ",".join("?" * len(rows[0]))
            with db:  # commit each version, so an interrupted run keeps what finished
                db.executemany(f"INSERT OR REPLACE INTO results VALUES ({placeholders})", rows)
            written += len(rows)
    return written
