"""Audit a downloaded M&Ms release before anything is trained or split."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

from voxtrust.loader import load_case
from voxtrust.reconstruct import GeometryError, as_labels, check_alignment
from voxtrust.split import ID_COLUMN, VENDOR_COLUMN


@dataclass
class Case:
    patient: str
    vendor: str
    ed: int
    es: int
    image: Path | None = None
    truth: Path | None = None
    problems: list[str] = field(default_factory=list)  # make the case unusable
    warnings: list[str] = field(default_factory=list)  # gate findings asking for review
    fingerprint: str = ""


def read_cases(root: Path) -> list[Case]:
    """One case per row of the information file, with its files located under root."""
    tables = sorted(root.glob("*.csv"))
    if len(tables) != 1:
        raise ValueError(f"Expected one information CSV in {root}, found {len(tables)}")
    images = {p.name.removesuffix("_sa.nii.gz"): p for p in root.rglob("*_sa.nii.gz")}
    with tables[0].open(newline="", encoding="utf-8-sig") as stream:
        cases = [
            Case(row[ID_COLUMN].strip(), row[VENDOR_COLUMN].strip(), int(row["ED"]), int(row["ES"]))
            for row in csv.DictReader(stream)
        ]
    for case in cases:
        case.image = images.get(case.patient)
        if case.image is not None:
            truth = case.image.with_name(f"{case.patient}_sa_gt.nii.gz")
            case.truth = truth if truth.is_file() else None
    return cases


def audit_case(case: Case) -> Case:
    if case.image is None or case.truth is None:
        case.problems.append("image or expert mask file is missing")
        return case
    try:
        _audit_files(case)
    except (GeometryError, OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        case.problems.append(f"{type(error).__name__}: {error}")
    return case


def _audit_files(case: Case) -> None:
    truth = nib.load(case.truth)
    if truth.ndim != 4:
        case.problems.append(f"expert mask is {truth.ndim}D, expected 4D")
        return
    labels = as_labels(np.asanyarray(truth.dataobj))
    if case.ed == case.es:
        _frames_from_mask(case, labels)

    annotated = set(np.flatnonzero(labels.any(axis=(0, 1, 2))).tolist())
    if annotated != {case.ed, case.es}:
        case.problems.append(
            f"mask frames {sorted(annotated)} differ from ED/ES {[case.ed, case.es]}"
        )

    digest = hashlib.sha256()
    for name, frame in (("ED", case.ed), ("ES", case.es)):
        loaded = load_case(case.image, frame)
        for finding in loaded.report.findings:
            target = case.problems if loaded.image is None else case.warnings
            target.append(f"{name} {finding.code}")
        if loaded.image is None:
            continue
        check_alignment(loaded.image, truth.slicer[..., frame])
        digest.update(np.asanyarray(loaded.image.dataobj).tobytes())
    case.fingerprint = digest.hexdigest()


def duplicates(cases: list[Case]) -> list[list[str]]:
    """Groups of patients whose ED and ES voxels are identical."""
    groups: dict[str, list[str]] = {}
    for case in cases:
        if case.fingerprint:
            groups.setdefault(case.fingerprint, []).append(case.patient)
    return [sorted(ids) for ids in groups.values() if len(ids) > 1]


def _frames_from_mask(case: Case, labels: np.ndarray) -> None:
    """Some rows list no frames. Take the two annotated ones; end-diastole has more LV blood."""
    frames = np.flatnonzero(labels.any(axis=(0, 1, 2)))
    if len(frames) != 2:
        return  # left unchanged, so the mismatch is reported
    case.es, case.ed = sorted((int(f) for f in frames), key=lambda f: (labels[..., f] == 1).sum())
    case.warnings.append("ED frames_from_mask")


def exclusions(cases: list[Case]) -> dict[str, str]:
    """Patients to leave out, with the reason.

    Identical copies keep one. Copies that disagree on vendor or expert mask are all dropped,
    because there is no way to know which record is right.
    """
    excluded = {c.patient: "; ".join(c.problems) for c in cases if c.problems}
    by_id = {c.patient: c for c in cases}
    for group in duplicates([c for c in cases if not c.problems]):
        first = by_id[group[0]]
        agree = all(
            by_id[p].vendor == first.vendor and _same_truth(first, by_id[p]) for p in group[1:]
        )
        for patient in group[1:] if agree else group:
            others = ", ".join(p for p in group if p != patient)
            reason = "copy of" if agree else "same scan but different record from"
            excluded[patient] = f"{reason} {others}"
    return excluded


def _same_truth(a: Case, b: Case) -> bool:
    x, y = (np.asanyarray(nib.load(c.truth).dataobj) for c in (a, b))
    return x.shape == y.shape and bool(np.array_equal(np.rint(x), np.rint(y)))
