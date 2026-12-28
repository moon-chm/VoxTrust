import nibabel as nib
import numpy as np

from voxtrust.loader import load_case


def test_millimetres_are_assumed_only_when_declared(tmp_path):
    data = np.random.default_rng(0).uniform(0, 100, (96, 96, 8)).astype(np.float32)
    for name, unit in (("none", "unknown"), ("metres", "meter")):
        image = nib.Nifti1Image(data, np.diag([1.4, 1.4, 9, 1]))
        image.header.set_xyzt_units(unit)
        nib.save(image, tmp_path / f"{name}.nii.gz")

    assert "units_unknown" in load_case(tmp_path / "none.nii.gz").report.codes
    declared = load_case(tmp_path / "none.nii.gz", units_mm=True)
    assert "units_unknown" not in declared.report.codes and declared.image is not None
    # Declaring millimetres never overrides a file that records another unit.
    assert "units" in load_case(tmp_path / "metres.nii.gz", units_mm=True).report.codes
