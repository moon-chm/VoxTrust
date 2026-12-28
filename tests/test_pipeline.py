"""Pipeline behaviour with a stand-in model, so no weights are needed."""

import json

import nibabel as nib
import numpy as np
import pytest
from helpers import make_data, make_image, save

from voxtrust.pipeline import run_case
from voxtrust.reconstruct import GeometryError


def fake_segmenter(labels, shift=0.0):
    def segment(image_path, mask_path):
        image = nib.load(image_path)
        mask = np.zeros(image.shape, np.uint8)
        for label in labels:
            mask[10 * label : 10 * label + 8, 20:40, 2:6] = label
        affine = image.affine.copy()
        affine[0, 3] += shift
        nib.save(nib.Nifti1Image(mask, affine), mask_path)
        return {"model": "fake"}

    return segment


def never_called(*_):
    raise AssertionError("a refused case must not reach the model")


def test_processed_case_writes_mask_meshes_and_report(tmp_path):
    source = save(make_image(), tmp_path / "case.nii.gz")
    record = run_case(source, tmp_path / "out", segmenter=fake_segmenter([1, 2, 3]))
    assert record["gate"]["status"] == "review"
    assert record["structures"]["rv"]["volume_ml"] == pytest.approx(8 * 20 * 4 * 12.5 / 1000)
    assert {p.name for p in (tmp_path / "out").glob("*.obj")} == {
        "lv_blood_pool.obj",
        "lv_myocardium.obj",
        "rv.obj",
    }
    assert json.loads((tmp_path / "out" / "report.json").read_text())["source_sha256"]


def test_odd_anatomy_needs_review(tmp_path):
    source = save(make_image(), tmp_path / "case.nii.gz")
    # Separate blocks: the myocardium does not surround the blood pool.
    record = run_case(source, tmp_path / "out", segmenter=fake_segmenter([1, 2, 3]))
    assert "open_myocardium" in {f["code"] for f in record["gate"]["findings"]}


def test_missing_structure_needs_review(tmp_path):
    source = save(make_image(), tmp_path / "case.nii.gz")
    record = run_case(source, tmp_path / "out", segmenter=fake_segmenter([1]))
    assert record["gate"]["status"] == "review"


def test_refused_case_never_reaches_model(tmp_path):
    data = make_data()
    data[..., 4] = 0
    source = save(make_image(data), tmp_path / "case.nii.gz")
    record = run_case(source, tmp_path / "out", segmenter=never_called)
    assert record["gate"]["status"] == "refuse"
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["report.json"]


def test_misaligned_model_output_is_an_error(tmp_path):
    source = save(make_image(), tmp_path / "case.nii.gz")
    with pytest.raises(GeometryError):
        run_case(source, tmp_path / "out", segmenter=fake_segmenter([1], shift=5.0))


def test_existing_results_are_not_overwritten(tmp_path):
    source = save(make_image(), tmp_path / "case.nii.gz")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "report.json").write_text("{}")
    with pytest.raises(FileExistsError):
        run_case(source, tmp_path / "out", segmenter=never_called)
