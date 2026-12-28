"""Convert the train and validation patients to nnU-Net's layout.

Calibration and test patients are deliberately not written, so they cannot influence
preprocessing statistics, training or model selection.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from voxtrust.dataset import Case, audit_case, read_cases
from voxtrust.reconstruct import LABELS, as_labels

DATASET = "Dataset501_VoxTrust"
ENSEMBLE_SIZE = 5
TRAINING_SPLITS = ("train", "validation")


def prepare(root: Path, split_path: Path, out: Path) -> dict[str, list[str]]:
    """Write raw data, dataset.json and splits_final.json. Returns case names per split."""
    with split_path.open(newline="", encoding="utf-8") as stream:
        split = {row["patient"]: row["split"] for row in csv.DictReader(stream)}
    cases = {c.patient: c for c in read_cases(root) if split.get(c.patient) in TRAINING_SPLITS}

    raw = out / "raw" / DATASET
    images, labels = raw / "imagesTr", raw / "labelsTr"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(exist_ok=True)
    names: dict[str, list[str]] = {name: [] for name in TRAINING_SPLITS}
    for patient in sorted(p for p, s in split.items() if s in TRAINING_SPLITS):
        case = audit_case(cases[patient])  # resolves missing ED/ES from the mask
        if case.problems:
            raise ValueError(f"{patient} is in the split but fails the audit: {case.problems}")
        names[split[patient]] += _write_frames(case, images, labels)

    total = sum(map(len, names.values()))
    description = {
        "channel_names": {"0": "cineMRI"},
        "labels": {"background": 0, **{name: label for label, name in LABELS.items()}},
        "numTraining": total,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIO",  # reorienting would mix up the slice axis
    }
    (raw / "dataset.json").write_text(json.dumps(description, indent=2), encoding="utf-8")

    preprocessed = out / "preprocessed" / DATASET
    preprocessed.mkdir(parents=True, exist_ok=True)
    # Five identical folds: each is an independent training, together the ensemble.
    folds = [{"train": names["train"], "val": names["validation"]}] * ENSEMBLE_SIZE
    (preprocessed / "splits_final.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    return names


def _write_frames(case: Case, images: Path, labels: Path) -> list[str]:
    image, truth = nib.load(case.image), nib.load(case.truth)
    written = []
    for phase, frame in (("ED", case.ed), ("ES", case.es)):
        name = f"{case.patient}_{phase}"
        volume = image.slicer[..., frame]
        mask = as_labels(np.asanyarray(truth.dataobj[..., frame]))
        # The mask takes the image's geometry; the audit already checked they agree.
        header = volume.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1, 0)
        nib.save(volume, images / f"{name}_0000.nii.gz")
        nib.save(nib.Nifti1Image(mask, volume.affine, header), labels / f"{name}.nii.gz")
        written.append(name)
    return written
