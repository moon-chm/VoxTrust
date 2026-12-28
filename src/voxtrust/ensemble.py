"""Several models on the same scan: a majority-vote mask, where they differ, and by how much.

Agreement is not proof of correctness: models trained on the same data can share a mistake.
No threshold is applied here; that has to be chosen on the calibration patients.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import nibabel as nib
import numpy as np

from voxtrust.reconstruct import LABELS, as_labels
from voxtrust.segment import trained_session
from voxtrust.uncertainty import disagreement_map, pairwise_dice

Member = tuple[Callable[[Path, Path], dict], dict]  # segmenting function and its identity


def majority_vote(masks: list[np.ndarray]) -> np.ndarray:
    """The most common label per voxel. A tie goes to the lower label, so background first."""
    values = np.unique(np.stack(masks))
    votes = np.stack([sum(mask == value for mask in masks) for value in values])
    return values[votes.argmax(axis=0)].astype(np.uint8)


def combine(members: Sequence[Member], name: str) -> Member:
    """One segmenter made of several. It also writes disagreement.nii.gz beside the mask."""
    if len(members) < 2:
        raise ValueError("An ensemble needs at least two models")
    parts = sorted(f"{identity['model']}@{identity['revision']}" for _, identity in members)
    if len(set(parts)) != len(parts):
        raise ValueError("The same model is in the ensemble twice")
    identity = {
        "model": f"{name}/ensemble{len(members)}",
        "revision": hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16],
    }

    def run(image_path: Path, mask_path: Path) -> dict:
        masks = []
        with tempfile.TemporaryDirectory() as folder:
            for number, (segment, _) in enumerate(members):
                path = Path(folder) / f"member{number}.nii.gz"
                segment(image_path, path)
                image = nib.load(path)
                masks.append(as_labels(np.array(image.dataobj)))
                affine = image.affine
        nib.save(nib.Nifti1Image(majority_vote(masks), affine), mask_path)
        differing = nib.Nifti1Image(disagreement_map(masks), affine)
        nib.save(differing, mask_path.parent / "disagreement.nii.gz")
        agreement = {}
        for label, structure in LABELS.items():
            value = pairwise_dice(masks, label)
            agreement[structure] = None if value is None else round(value, 4)
        return {**identity, "agreement": agreement}

    return run, identity


@contextmanager
def trained_ensemble(folder: Path, folds: Sequence[int]) -> Iterator[Member]:
    """One or more finished trainings of ours. A single fold is used as it is."""
    contexts = [trained_session(folder, fold) for fold in folds]
    members = [context.__enter__() for context in contexts]
    try:
        yield members[0] if len(members) == 1 else combine(members, folder.name)
    finally:
        for context in reversed(contexts):
            context.__exit__(None, None, None)
