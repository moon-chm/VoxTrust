import sqlite3
from contextlib import closing

import nibabel as nib
import numpy as np
import pytest
from helpers import make_image, save

from voxtrust.evaluate import evaluate_case
from voxtrust.metrics import bootstrap_interval, score
from voxtrust.reconstruct import GeometryError

AFFINE = np.diag([1.25, 1.25, 8.0, 1.0])


def block(offset=0):
    mask = np.zeros((40, 40, 8), np.uint8)
    mask[10 + offset : 20 + offset, 10:20, 2:6] = 1
    return mask


def test_identical_masks_are_perfect():
    result = score(block(), block(), AFFINE, 1)
    assert (result.dice, result.hd95_mm, result.nsd) == (1.0, 0.0, 1.0)
    assert result.volume_error_ml == 0


def test_boundary_distance_uses_millimetres():
    result = score(block(4), block(), AFFINE, 1)
    assert result.dice == pytest.approx(0.6)
    assert result.hd95_mm == pytest.approx(4 * 1.25)


@pytest.mark.parametrize(
    ("prediction", "truth", "note", "dice"),
    [
        (block() * 0, block(), "missed", 0.0),
        (block(), block() * 0, "spurious", 0.0),
        (block() * 0, block() * 0, "absent", None),
    ],
)
def test_empty_masks_are_never_guessed(prediction, truth, note, dice):
    result = score(prediction, truth, AFFINE, 1)
    assert (result.note, result.dice, result.hd95_mm) == (note, dice, None)


def test_bootstrap_interval():
    mean, low, high = bootstrap_interval([0.8, 0.9, 0.85, 0.95, 0.7])
    assert mean == pytest.approx(0.84)
    assert 0.7 <= low < mean < high <= 0.95
    with pytest.raises(ValueError):
        bootstrap_interval([0.9])


def threshold_segmenter(image_path, mask_path):
    """Stand-in model: brightness above a threshold is structure 1."""
    image = nib.load(image_path)
    mask = (np.asanyarray(image.dataobj) > 300).astype(np.uint8)
    nib.save(nib.Nifti1Image(mask, image.affine), mask_path)
    return {"model": "threshold", "revision": "1"}


@pytest.fixture
def case(tmp_path):
    x, y = np.indices((96, 96))
    disc = (np.hypot(x - 48, y - 48) < 20)[..., None].repeat(10, axis=2)
    source = save(make_image((20 + 480 * disc).astype(np.int16)), tmp_path / "image.nii.gz")
    affine = nib.load(source).affine
    truth = save(nib.Nifti1Image(disc.astype(np.uint8), affine), tmp_path / "truth.nii.gz")
    return source, truth, tmp_path / "results.sqlite"


def rows(db, sql):
    with closing(sqlite3.connect(db)) as connection:
        return connection.execute(sql).fetchall()


def test_sweep_stores_every_version_once(case):
    source, truth, db = case
    names, levels = ("rician_noise", "slice_shift"), (1, 5)
    for _ in range(2):  # a repeat replaces rows, it does not add them
        written = evaluate_case(source, truth, db, threshold_segmenter, names=names, levels=levels)
        assert written == 5 * 3
    assert rows(db, "SELECT COUNT(*) FROM results") == [(15,)]

    dice = dict(
        ((name, level), value)
        for name, level, value in rows(
            db, "SELECT degradation, level, dice FROM results WHERE structure='lv_blood_pool'"
        )
    )
    assert dice["clean", 0] == 1.0
    assert dice["rician_noise", 5] < dice["rician_noise", 1]
    # The truth moves with the slices, so a model that follows the anatomy still scores fully.
    assert dice["slice_shift", 5] == 1.0


def test_misaligned_truth_is_rejected(case):
    source, truth, db = case
    image = nib.load(truth)
    shifted = image.affine.copy()
    shifted[0, 3] += 3
    nib.save(nib.Nifti1Image(np.asanyarray(image.dataobj), shifted), truth)
    with pytest.raises(GeometryError):
        evaluate_case(source, truth, db, threshold_segmenter)
    assert not db.exists()
