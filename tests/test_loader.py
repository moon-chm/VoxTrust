"""Gate 1: feed broken inputs on purpose and check each is caught."""

import numpy as np
import pytest
from helpers import make_data, make_image, patch_header, save

from voxtrust.loader import load_case
from voxtrust.report import Status


@pytest.fixture
def path(tmp_path):
    return tmp_path / "case.nii.gz"


def check(path, code, status=Status.REFUSE, **kwargs):
    result = load_case(path, **kwargs)
    assert code in result.report.codes, result.report.findings
    assert result.report.status is status
    assert (result.image is None) == (status is Status.REFUSE)


def test_good_volume_is_accepted(path):
    result = load_case(save(make_image(), path))
    assert result.report.status is Status.ACCEPT, result.report.findings
    assert result.image.shape == (96, 96, 10)
    assert result.report.not_checked


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_invalid_spacing_is_refused_not_defaulted(path, bad):
    save(make_image(), path)
    patch_header(path, pixdim=[1, bad, 1.25, 8, 0, 0, 0, 0])
    check(path, "spacing_missing")


def test_missing_orientation(path):
    patch_header(save(make_image(), path), qform_code=0, sform_code=0)
    check(path, "orientation_missing")


def test_conflicting_orientation(path):
    save(make_image(), path)
    patch_header(path, srow_x=[1.25, 0, 0, 50])
    check(path, "orientation_conflict")


def test_spacing_disagrees_with_affine(path):
    save(make_image(), path)
    patch_header(path, pixdim=[1, 1.5, 1.25, 8, 0, 0, 0, 0], qform_code=0)
    check(path, "spacing_conflict")


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_voxels(path, value):
    data = make_data().astype(np.float32)
    data[10, 10, 5] = value
    check(save(make_image(data), path), "non_finite")


def test_constant_volume(path):
    check(save(make_image(np.full((96, 96, 10), 7, np.int16)), path), "constant")


def test_blank_middle_slice(path):
    data = make_data()
    data[..., 4] = 0
    check(save(make_image(data), path), "blank_slice")


def test_blank_end_slice_needs_review(path):
    data = make_data()
    data[..., 0] = 0
    check(save(make_image(data), path), "blank_end_slice", Status.REVIEW)


def test_too_few_slices(path):
    check(save(make_image(make_data((96, 96, 2))), path), "too_small")


def test_unknown_units_need_review(path):
    check(save(make_image(units=None), path), "units_unknown", Status.REVIEW)


def test_placeholder_spacing_needs_review(path):
    save(make_image(spacing=(1.0, 1.0, 1.0)), path)
    check(path, "spacing_suspicious", Status.REVIEW)


def test_4d_requires_a_frame(path):
    save(make_image(make_data((96, 96, 10, 3))), path)
    check(path, "frame")
    check(path, "frame", frame=3)
    result = load_case(path, frame=2)
    assert result.report.status is Status.ACCEPT, result.report.findings
    np.testing.assert_array_equal(result.image.dataobj, make_data((96, 96, 10, 3))[..., 2])


def test_truncated_file(path):
    save(make_image(), path)
    path.write_bytes(path.read_bytes()[:2000])
    check(path, "unreadable")


def test_wrong_format(tmp_path):
    other = tmp_path / "scan.png"
    other.write_bytes(b"not a scan")
    check(other, "format")
