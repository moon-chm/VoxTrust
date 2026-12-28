"""Mesh and volume correctness against a shape of known size."""

import nibabel as nib
import numpy as np
import pytest
from helpers import make_image

from voxtrust.reconstruct import GeometryError, check_alignment, surface, volume_ml

RADIUS = 30.0
CENTRE = np.array([10.0, -20.0, 5.0])
SPHERE_ML = 4 / 3 * np.pi * RADIUS**3 / 1000


def sphere(flip: bool):
    """A sphere on anisotropic voxels, optionally with a mirrored x axis."""
    shape = (80, 80, 24)
    spacing = np.array([-1.0 if flip else 1.0, 1.0, 4.0])
    affine = np.diag([*spacing, 1.0])
    affine[:3, 3] = CENTRE - spacing * (np.array(shape) - 1) / 2
    grid = np.stack(np.indices(shape), axis=-1)
    distance = np.linalg.norm(nib.affines.apply_affine(affine, grid) - CENTRE, axis=-1)
    return (distance <= RADIUS).astype(np.uint8), affine


def mesh_volume_ml(vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 / 1000)


@pytest.mark.parametrize("flip", [False, True])
def test_sphere_volume_position_and_winding(flip):
    mask, affine = sphere(flip)
    assert volume_ml(mask, affine, 1) == pytest.approx(SPHERE_ML, rel=0.03)
    vertices, faces = surface(mask, affine, 1)
    # Positive signed volume means the faces point outwards.
    assert mesh_volume_ml(vertices, faces) == pytest.approx(SPHERE_ML, rel=0.05)
    np.testing.assert_allclose((vertices.min(0) + vertices.max(0)) / 2, CENTRE, atol=2.0)


def test_absent_label_gives_no_mesh():
    assert surface(np.zeros((8, 8, 8), np.uint8), np.eye(4), 1) is None


def test_misaligned_mask_is_rejected():
    image = make_image()
    mask = np.zeros(image.shape, np.uint8)
    check_alignment(image, nib.Nifti1Image(mask, image.affine))
    with pytest.raises(GeometryError):
        check_alignment(image, nib.Nifti1Image(mask[:-1], image.affine))
    shifted = image.affine.copy()
    shifted[0, 3] += 2
    with pytest.raises(GeometryError):
        check_alignment(image, nib.Nifti1Image(mask, shifted))
