import nibabel as nib
import numpy as np
import pytest
from helpers import make_image, save

from voxtrust.dataset import audit_case, exclusions, read_cases
from voxtrust.prepare import DATASET, prepare
from voxtrust.reconstruct import GeometryError, as_labels


def add_case(root, patient, seed, mask_shift=0, label=1.00000002):
    """A 4D scan with frames 1 (large LV) and 3 (small LV) annotated."""
    folder = root / "Training" / patient
    folder.mkdir(parents=True)
    data = np.random.default_rng(seed).integers(1, 1000, (96, 96, 8, 4)).astype(np.int16)
    mask = np.zeros(data.shape, np.float32)
    mask[20 + mask_shift : 60, 20:60, 2:6, 1] = label
    mask[20 + mask_shift : 40, 20:40, 2:6, 3] = label
    save(make_image(data), folder / f"{patient}_sa.nii.gz")
    save(make_image(mask), folder / f"{patient}_sa_gt.nii.gz")


def write_table(root, rows):
    lines = ["External code,Vendor,ED,ES"] + [",".join(map(str, row)) for row in rows]
    (root / "info.csv").write_text("\n".join(lines))


def test_audit_finds_frames_copies_and_conflicts(tmp_path):
    add_case(tmp_path, "good", 1)
    add_case(tmp_path, "copy_a", 2)
    add_case(tmp_path, "copy_b", 2)
    add_case(tmp_path, "clash_a", 3)
    add_case(tmp_path, "clash_b", 3, mask_shift=4)
    ids = ["good", "copy_a", "copy_b", "clash_a", "clash_b", "absent"]
    write_table(tmp_path, [(p, "A", 0 if p == "good" else 1, 0 if p == "good" else 3) for p in ids])

    cases = [audit_case(c) for c in read_cases(tmp_path)]
    good = cases[0]
    assert (good.problems, good.ed, good.es) == ([], 1, 3)
    excluded = exclusions(cases)
    assert set(excluded) == {"copy_b", "clash_a", "clash_b", "absent"}
    assert excluded["copy_b"] == "copy of copy_a"


def test_wrong_frames_are_reported(tmp_path):
    add_case(tmp_path, "p", 1)
    write_table(tmp_path, [("p", "A", 0, 2)])
    assert "differ from ED/ES" in audit_case(read_cases(tmp_path)[0]).problems[0]


def test_labels_tolerate_only_scaling_error():
    np.testing.assert_array_equal(as_labels(np.array([0.0, 1.00000002, 3.00000006])), [0, 1, 3])
    for bad in (1.4, 4.0, np.nan):
        with pytest.raises(GeometryError):
            as_labels(np.array([bad]))


def test_evaluation_accepts_scaled_masks_as_stored(tmp_path):
    add_case(tmp_path, "p", 1)
    mask = nib.load(tmp_path / "Training" / "p" / "p_sa_gt.nii.gz")
    assert as_labels(np.asanyarray(mask.dataobj)).max() == 1


def test_training_data_excludes_test_patients(tmp_path):
    for i, patient in enumerate(["tr", "va", "te"]):
        add_case(tmp_path, patient, i)
    write_table(tmp_path, [(p, "A", 1, 3) for p in ["tr", "va", "te"]])
    (tmp_path / "other").mkdir()
    split = tmp_path / "other" / "split.csv"
    split.write_text("patient,split\ntr,train\nva,validation\nte,test_other_vendor\n")

    out = tmp_path / "nnunet"
    names = prepare(tmp_path, split, out)

    assert names == {"train": ["tr_ED", "tr_ES"], "validation": ["va_ED", "va_ES"]}
    written = sorted(p.name for p in (out / "raw" / DATASET / "imagesTr").iterdir())
    assert not any(name.startswith("te") for name in written) and len(written) == 4
    mask = nib.load(out / "raw" / DATASET / "labelsTr" / "tr_ED.nii.gz")
    assert np.asanyarray(mask.dataobj).dtype == np.uint8
