"""Controlled image degradations at five severity levels.

These are approximations made on magnitude images, not on raw scanner data. The level values are
provisional: they have not been calibrated against real scans.

Every function is deterministic for a given generator. The same generator state is used for all
levels of one degradation and case, so levels differ in strength, not in random pattern.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

LEVELS = (1, 2, 3, 4, 5)
PHASE_AXIS = 1  # NIfTI does not reliably record the phase-encoding direction


@dataclass(frozen=True)
class Degraded:
    image: np.ndarray
    # In-plane voxel shift of each slice, if anatomy moved. The truth mask must move with it.
    slice_shifts: np.ndarray | None = None


def rician_noise(data, level, rng, spacing) -> Degraded:
    sigma = (0.02, 0.04, 0.07, 0.11, 0.16)[level - 1] * np.percentile(data, 99)
    real = data + sigma * rng.standard_normal(data.shape)
    imaginary = sigma * rng.standard_normal(data.shape)
    return Degraded(np.hypot(real, imaginary))


def bias_field(data, level, rng, spacing) -> Degraded:
    """Smooth multiplicative shading, as from uneven coil sensitivity."""
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in data.shape), indexing="ij")
    terms = (x, y, z, x * x, y * y, x * y)
    weights = rng.uniform(-1, 1, len(terms))
    field = sum(w * t for w, t in zip(weights, terms, strict=True))
    field /= np.abs(field).max()
    return Degraded(data * np.exp((0.15, 0.3, 0.5, 0.7, 0.9)[level - 1] * field))


def blur(data, level, rng, spacing) -> Degraded:
    sigma_mm = (0.6, 1.0, 1.5, 2.1, 2.8)[level - 1]
    sigma = (sigma_mm / spacing[0], sigma_mm / spacing[1], 0)
    return Degraded(ndimage.gaussian_filter(data, sigma))


def low_resolution(data, level, rng, spacing) -> Degraded:
    """Coarser in-plane acquisition: keep only the centre of k-space."""
    keep = (0.75, 0.6, 0.45, 0.35, 0.25)[level - 1]
    kspace = np.fft.fftshift(np.fft.fft2(data, axes=(0, 1)), axes=(0, 1))
    window = np.zeros(data.shape[:2])
    ranges = []
    for n in data.shape[:2]:
        width = max(2, round(n * keep))
        start = n // 2 - width // 2
        ranges.append(slice(start, start + width))
    window[ranges[0], ranges[1]] = 1
    kspace *= window[..., None]
    return Degraded(np.abs(np.fft.ifft2(np.fft.ifftshift(kspace, axes=(0, 1)), axes=(0, 1))))


def motion(data, level, rng, spacing) -> Degraded:
    """In-plane movement during acquisition: outer k-space lines come from moved poses.

    The central lines, which set where anatomy appears, stay in the original pose, so the truth
    mask remains valid.
    """
    fraction = (0.1, 0.2, 0.3, 0.45, 0.6)[level - 1]
    shift_mm = (1.5, 2.5, 4.0, 6.0, 8.0)[level - 1]
    degrees = (1.0, 2.0, 3.0, 4.0, 5.0)[level - 1]
    lines = data.shape[PHASE_AXIS]
    frequency = np.abs(np.fft.fftfreq(lines))
    outer = np.flatnonzero(frequency > 0.04)

    kspace = np.fft.fft2(data, axes=(0, 1))
    out = kspace.copy()
    # Draw all random numbers before using the level, so levels share one pattern.
    order = rng.permutation(len(outer))
    directions = rng.uniform(-1, 1, (4, 3))
    chosen = outer[order[: round(fraction * len(outer))]]
    for part, (dx, dy, turn) in zip(np.array_split(chosen, 4), directions, strict=True):
        moved = ndimage.rotate(
            data, turn * degrees, axes=(0, 1), reshape=False, order=1, mode="nearest"
        )
        moved = ndimage.shift(
            moved,
            (dx * shift_mm / spacing[0], dy * shift_mm / spacing[1], 0),
            order=1,
            mode="nearest",
        )
        out[:, part, :] = np.fft.fft2(moved, axes=(0, 1))[:, part, :]
    return Degraded(np.abs(np.fft.ifft2(out, axes=(0, 1))))


def ghosting(data, level, rng, spacing) -> Degraded:
    """Periodic error on every other k-space line, giving a displaced copy of the anatomy."""
    strength = (0.08, 0.16, 0.28, 0.42, 0.6)[level - 1]
    kspace = np.fft.fft2(data, axes=(0, 1))
    modulation = np.ones(data.shape[PHASE_AXIS])
    modulation[1::2] = 1 - strength
    shape = [1, 1, 1]
    shape[PHASE_AXIS] = -1
    return Degraded(np.abs(np.fft.ifft2(kspace * modulation.reshape(shape), axes=(0, 1))))


def thick_slices(data, level, rng, spacing) -> Degraded:
    """More through-plane partial volume: blend each slice with its neighbours."""
    weight = (0.1, 0.18, 0.27, 0.37, 0.48)[level - 1]
    padded = np.pad(data, ((0, 0), (0, 0), (1, 1)), mode="edge")
    neighbours = (padded[..., :-2] + padded[..., 2:]) / 2
    return Degraded((1 - weight) * data + weight * neighbours)


def slice_shift(data, level, rng, spacing) -> Degraded:
    """Slices misaligned by different breath-hold positions. Shifts are whole voxels."""
    largest_mm = (2.0, 3.5, 5.0, 7.5, 10.0)[level - 1]
    directions = rng.uniform(-1, 1, (data.shape[2], 2))
    shifts = np.rint(directions * largest_mm / np.array(spacing[:2])).astype(int)
    return Degraded(shift_slices(data, shifts), slice_shifts=shifts)


def shift_slices(volume: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Move each slice by whole voxels, without interpolating. Used for images and masks."""
    moved = [
        ndimage.shift(volume[..., z], shifts[z], order=0, mode="nearest")
        for z in range(volume.shape[2])
    ]
    return np.stack(moved, axis=2)


DEGRADATIONS: dict[str, Callable[..., Degraded]] = {
    "rician_noise": rician_noise,
    "bias_field": bias_field,
    "blur": blur,
    "low_resolution": low_resolution,
    "motion": motion,
    "ghosting": ghosting,
    "thick_slices": thick_slices,
    "slice_shift": slice_shift,
}


def degrade(
    data: np.ndarray,
    name: str,
    level: int,
    spacing: tuple[float, float, float],
    case_key: str,
    seed: int = 0,
) -> Degraded:
    if level not in LEVELS:
        raise ValueError(f"Level must be one of {LEVELS}, got {level}")
    digest = hashlib.sha256(f"{seed}/{case_key}/{name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    source = np.asarray(data, dtype=np.float32)
    result = DEGRADATIONS[name](source, level, rng, spacing)
    return Degraded(result.image.astype(np.float32), result.slice_shifts)
