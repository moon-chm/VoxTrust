import numpy as np
import pytest

from voxtrust.plausibility import check_anatomy
from voxtrust.report import Report, Status
from voxtrust.split import count_split, make_split, write_split
from voxtrust.uncertainty import disagreement_map, failure_auroc, pairwise_dice, risk_coverage


def heart():
    """Blood pool inside a ring of myocardium, with the right ventricle beside it."""
    x, y = np.indices((64, 64))
    mask = np.zeros((64, 64, 7), np.uint8)
    for z in range(7):
        radius = np.hypot(x - 28, y - 32)
        mask[..., z][radius < 14] = 2
        mask[..., z][radius < 9] = 1
        mask[..., z][(np.hypot(x - 48, y - 32) < 8) & (radius >= 14)] = 3
    return mask


def codes(mask):
    report = Report()
    check_anatomy(mask, report)
    assert report.status in (Status.ACCEPT, Status.REVIEW)  # never refuses or edits
    return report.codes


def test_normal_shape_passes():
    assert codes(heart()) == set()


def test_each_rule_fires():
    gap = heart()
    gap[..., 3][gap[..., 3] == 3] = 0
    assert "slice_gap" in codes(gap)

    piece = heart()
    piece[2:14, 2:14, 1:6] = 3
    assert "split_structure" in codes(piece)

    opened = heart()
    opened[28:, :, 3][opened[28:, :, 3] == 2] = 0
    assert "open_myocardium" in codes(opened)

    jump = heart()
    jump[..., 3][jump[..., 3] == 1] = 2
    jump[28, 32, 3] = 1
    assert "area_jump" in codes(jump)

    missing = heart()
    missing[missing == 3] = 0
    assert "structure_missing" in codes(missing)


def test_model_agreement():
    a = heart()
    assert pairwise_dice([a, a, a], 1) == 1.0
    assert pairwise_dice([a, np.zeros_like(a)], 1) == 0.0
    assert pairwise_dice([np.zeros_like(a)] * 2, 1) is None
    unsure = disagreement_map([a, a, np.zeros_like(a)])
    assert unsure[28, 32, 0] == pytest.approx(1 / 3)
    assert unsure[0, 0, 0] == 0


def test_useful_and_useless_confidence():
    confidence, error = [0.9, 0.8, 0.7, 0.6], [0.0, 0.1, 0.2, 0.9]
    coverage, risk = risk_coverage(confidence, error)
    np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 1])
    np.testing.assert_allclose(risk, [0.0, 0.05, 0.1, 0.3])
    failed = [False, False, False, True]
    assert failure_auroc(confidence, failed) == 1.0
    assert failure_auroc(confidence[::-1], failed) == 0.0
    assert failure_auroc([0.5] * 4, failed) == 0.5
    assert failure_auroc(confidence, [False] * 4) is None
    # Tied confidence gives no way to choose, so risk is flat.
    np.testing.assert_allclose(risk_coverage([1, 1], [0, 1])[1], [0.5, 0.5])
    with pytest.raises(ValueError):
        risk_coverage([1.0, np.nan], [0, 1])


def patients():
    return [(f"{vendor}{i:02d}", vendor) for vendor in "ABCD" for i in range(20)]


def test_split_holds_vendors_out_and_is_stable():
    split = make_split(patients())
    assert split == make_split(patients()[::-1])
    assert {split[p] for p, v in patients() if v in "CD"} == {"test_other_vendor"}
    counts = [
        sum(split[p] == name for p, v in patients() if v == "A")
        for name in ("train", "validation", "calibration", "test_same_vendor")
    ]
    assert counts == [12, 2, 2, 4]
    with pytest.raises(ValueError):
        make_split([("x", "A"), ("x", "B")])


def test_split_file_is_written_once(tmp_path):
    out = tmp_path / "split.csv"
    write_split(patients(), out)
    assert sum(count_split(patients()).values()) == 80
    assert len(out.read_text().splitlines()) == 81
    with pytest.raises(FileExistsError):
        write_split(patients(), out)
