import numpy as np
import pytest

from voxtrust.degrade import DEGRADATIONS, LEVELS, degrade, shift_slices

SPACING = (1.25, 1.25, 8.0)


def phantom():
    """Discs that differ between slices, so through-plane effects are visible."""
    x, y = np.indices((96, 96))
    volume = np.full((96, 96, 8), 20.0, np.float32)
    for z in range(8):
        volume[..., z][np.hypot(x - 45, y - 50) < 12 + 2 * z] = 500
    return volume


def error(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


@pytest.mark.parametrize("name", DEGRADATIONS)
def test_deterministic_and_stronger_with_level(name):
    clean = phantom()
    untouched = clean.copy()
    results = [degrade(clean, name, level, SPACING, "case") for level in LEVELS]
    again = degrade(clean, name, 3, SPACING, "case")

    np.testing.assert_array_equal(results[2].image, again.image)
    np.testing.assert_array_equal(clean, untouched)
    for result in results:
        assert result.image.shape == clean.shape
        assert np.isfinite(result.image).all()
    errors = [error(result.image, clean) for result in results]
    assert errors[0] > 0
    assert errors[-1] > errors[0]
    # Periodic and shift errors can repeat structure, so allow a small dip between levels.
    assert all(b > a * 0.95 for a, b in zip(errors, errors[1:], strict=False)), errors


def test_seed_and_case_change_the_pattern():
    base = degrade(phantom(), "rician_noise", 3, SPACING, "case").image
    for other in (
        degrade(phantom(), "rician_noise", 3, SPACING, "other"),
        degrade(phantom(), "rician_noise", 3, SPACING, "case", seed=1),
    ):
        assert not np.array_equal(base, other.image)


def test_noise_is_rician_in_the_background():
    clean = np.zeros((128, 128, 8), np.float32)
    clean[:64] = 1000
    noisy = degrade(clean, "rician_noise", 3, SPACING, "case").image
    sigma = 0.07 * 1000
    # With no signal the magnitude follows a Rayleigh distribution.
    assert noisy[64:].mean() == pytest.approx(sigma * np.sqrt(np.pi / 2), rel=0.02)


def test_motion_leaves_anatomy_in_place():
    clean = phantom()
    moved = degrade(clean, "motion", 5, SPACING, "case").image

    def centre(volume):
        weights = np.clip(volume - 250, 0, None)
        return np.array([(i * weights).sum() / weights.sum() for i in np.indices(volume.shape)])

    np.testing.assert_allclose(centre(moved), centre(clean), atol=1.5)


def test_slice_shift_reports_exactly_what_moved():
    clean = phantom()
    result = degrade(clean, "slice_shift", 5, SPACING, "case")
    np.testing.assert_array_equal(result.image, shift_slices(clean, result.slice_shifts))
    assert np.abs(result.slice_shifts).max() <= round(10.0 / 1.25)


def test_invalid_level():
    with pytest.raises(ValueError):
        degrade(phantom(), "blur", 6, SPACING, "case")
