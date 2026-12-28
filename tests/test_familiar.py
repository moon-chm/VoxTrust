import nibabel as nib
import numpy as np
import pytest

from voxtrust.familiar import FEATURES, distance, features, fit
from voxtrust.pipeline import check_familiar
from voxtrust.report import Report, Status


def scan(seed, shape=(96, 96, 8)):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, shape[0])[:, None, None]
    data = 200 * np.exp(-(x**2) * rng.uniform(2, 4)) + rng.normal(0, rng.uniform(4, 9), shape)
    spacing = (rng.uniform(1.2, 1.5),) * 2 + (rng.uniform(8, 10),)
    return nib.Nifti1Image(np.abs(data).astype(np.float32), np.diag([*spacing, 1]))


def test_flags_a_different_image_and_passes_a_usual_one():
    reference = np.stack([features(scan(i)) for i in range(60)])
    model = fit(reference, np.stack([features(scan(i)) for i in range(100, 130)]))
    report = Report()
    check_familiar(scan(500), model, report)
    assert report.status is Status.ACCEPT
    noise = np.random.default_rng(0).uniform(0, 255, (96, 96, 8)).astype(np.float32)
    check_familiar(nib.Nifti1Image(noise, np.diag([1.4, 1.4, 9, 1])), model, report)
    assert report.codes == {"unfamiliar_image"}


def test_brightness_scale_does_not_matter():
    image = scan(1)
    louder = nib.Nifti1Image(image.get_fdata() * 7, image.affine)
    assert features(louder) == pytest.approx(features(image), rel=1e-4)
    assert len(features(image)) == len(FEATURES)


def test_old_file_is_refused():
    with pytest.raises(ValueError, match="fit it again"):
        distance({"features": ["x"]}, np.zeros(1))
