"""Phase 1 pipeline: check input, segment, check the mask lines up, build meshes, write a report."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import nibabel as nib
import numpy as np

from voxtrust import __version__
from voxtrust.familiar import distance, features
from voxtrust.loader import load_case
from voxtrust.plausibility import check_anatomy
from voxtrust.reconstruct import LABELS, check_alignment, surface, volume_ml, write_obj
from voxtrust.report import Report, Status
from voxtrust.segment import segment

Segmenter = Callable[[Path, Path], dict]


def run_case(
    source: Path,
    out_dir: Path,
    frame: int | None = None,
    segmenter: Segmenter = segment,
    thresholds: dict | None = None,
    familiar: dict | None = None,
    units_mm: bool = False,
) -> dict:
    """Process one case. A refused case never reaches the model."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {out_dir}")
    result = load_case(source, frame, units_mm)
    out_dir.mkdir(parents=True, exist_ok=True)

    record = {"voxtrust_version": __version__, "source": source.name, "frame": frame}
    if units_mm:
        record["units"] = "millimetres, declared by the user"
    if result.image is not None:
        record["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        if familiar is None:
            result.report.not_checked.append("whether this scan resembles the training scans")
        else:
            check_familiar(result.image, familiar, result.report)
        image_path, mask_path = out_dir / "image.nii.gz", out_dir / "mask.nii.gz"
        nib.save(result.image, image_path)
        record["model"] = segmenter(image_path, mask_path)

        mask_image = nib.load(mask_path)
        check_alignment(result.image, mask_image)
        mask = np.asanyarray(mask_image.dataobj)
        check_anatomy(mask, result.report)
        if thresholds is not None:
            check_agreement(record["model"], thresholds, result.report)
        record["structures"] = {}
        for label, name in LABELS.items():
            mesh = surface(mask, mask_image.affine, label)
            if mesh is None:
                continue  # already reported by check_anatomy
            write_obj(out_dir / f"{name}.obj", *mesh)
            record["structures"][name] = {
                "volume_ml": round(volume_ml(mask, mask_image.affine, label), 2)
            }

    record["gate"] = result.report.to_dict()
    (out_dir / "report.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def check_familiar(image: nib.Nifti1Image, familiar: dict, report: Report) -> None:
    """Gate 2. A flag asks for a human look; it does not refuse the scan."""
    far = distance(familiar, features(image))
    if far > familiar["cutoff"]:
        report.review(
            "unfamiliar_image",
            f"Unlike the training scans (distance {far:.1f}, usual up to {familiar['cutoff']:.1f})",
        )


def check_agreement(model: dict, thresholds: dict, report: Report) -> None:
    """Gate 4. Thresholds only mean something for the ensemble they were chosen on."""
    if model.get("revision") != thresholds["revision"] or "agreement" not in model:
        raise ValueError("The thresholds were chosen for a different model")
    for structure, value in model["agreement"].items():
        limit = thresholds["structures"].get(structure, {}).get("threshold")
        if limit is None:
            report.review("no_threshold", f"{structure}: no trust threshold could be set")
        elif value is None or value < limit:
            found = "no model found it" if value is None else f"agreement {value} below {limit}"
            report.review("low_agreement", f"{structure}: models disagree ({found})")


def is_refused(record: dict) -> bool:
    return record["gate"]["status"] == Status.REFUSE
