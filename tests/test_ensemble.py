import sqlite3
from contextlib import closing

import nibabel as nib
import numpy as np
import pytest
from test_dataset import add_case

from voxtrust.ensemble import combine, majority_vote
from voxtrust.evaluate import evaluate_case


def member(name, width):
    def run(image_path, mask_path):
        image = nib.load(image_path)
        mask = np.zeros(image.shape, np.uint8)
        mask[20 : 20 + width, 20:60, 2:6] = 1
        nib.save(nib.Nifti1Image(mask, image.affine), mask_path)
        return {"model": name, "revision": "1"}

    return run, {"model": name, "revision": "1"}


def test_majority_and_tie():
    masks = [np.array([1, 1, 2]), np.array([1, 0, 3]), np.array([1, 0, 3])]
    assert majority_vote(masks).tolist() == [1, 0, 3]
    assert majority_vote([np.array([2]), np.array([1])]).tolist() == [1]


def test_needs_two_different_models():
    with pytest.raises(ValueError, match="at least two"):
        combine([member("a", 40)], "x")
    with pytest.raises(ValueError, match="twice"):
        combine([member("a", 40), member("a", 40)], "x")


def test_ensemble_writes_disagreement_and_stores_agreement(tmp_path):
    add_case(tmp_path, "a1", 0)
    source = next(tmp_path.rglob("a1_sa.nii.gz"))
    truth = next(tmp_path.rglob("a1_sa_gt.nii.gz"))
    run, identity = combine([member("a", 40), member("b", 40), member("c", 20)], "x")

    mask_path = tmp_path / "mask.nii.gz"
    result = run(source, mask_path)
    differing = nib.load(tmp_path / "disagreement.nii.gz").get_fdata()
    assert result["model"] == "x/ensemble3" and identity["revision"] == result["revision"]
    assert result["agreement"]["lv_blood_pool"] < 1 and result["agreement"]["rv"] is None
    assert differing.max() == pytest.approx(1 / 3) and differing.min() == 0
    assert nib.load(mask_path).get_fdata().sum() > 0

    db = tmp_path / "results.sqlite"
    evaluate_case(source, truth, db, run, frame=1, names=(), levels=())
    with closing(sqlite3.connect(db)) as connection:
        stored = dict(connection.execute("SELECT structure, agreement FROM results"))
    assert stored["lv_blood_pool"] == result["agreement"]["lv_blood_pool"]
    assert stored["rv"] is None
