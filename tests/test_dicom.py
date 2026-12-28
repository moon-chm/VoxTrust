import zipfile

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
from fastapi.testclient import TestClient

from voxtrust.dicom import DicomError, convert
from voxtrust.loader import load_case
from voxtrust.server import create_app

NAME = "Secret^Patient"


def write_slice(
    path, z, moment, *, modality="MR", orientation="1\\0\\0\\0\\1\\0", series=None, position=None
):
    pixels = np.random.default_rng(z * 10 + moment).integers(1, 900, size=(80, 96))
    pixels[0, 0] = 1000 + z * 10 + moment  # marks which slice and moment this is
    image = sitk.GetImageFromArray(pixels.astype(np.int16))
    image.SetSpacing((1.25, 1.5))  # the writer takes pixel spacing from here
    tags = {
        "0008|0060": modality,
        "0010|0010": NAME,
        "0020|000e": series or f"1.2.3.{z}",
        "0020|0032": position or f"10\\20\\{z * 8}",
        "0020|0037": orientation,
        "0018|1060": str(moment * 40),
    }
    for key, value in tags.items():
        image.SetMetaData(key, value)
    writer = sitk.ImageFileWriter()
    writer.SetImageIO("GDCMImageIO")
    writer.KeepOriginalImageUIDOn()
    writer.SetFileName(str(path))
    writer.Execute(image)
    return path


def bundle(tmp_path, files):
    archive = tmp_path / "study.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for path in files:
            out.write(path, f"DICOM/{path.name}")
        out.writestr("../notes.txt", "not an image")
    return archive


def study(tmp_path, places=range(5), moments=range(3)):
    return [write_slice(tmp_path / f"{z}_{t}.dcm", z, t) for z in places for t in reversed(moments)]


def test_converts_a_cine_study(tmp_path):
    out = tmp_path / "out.nii.gz"
    convert(bundle(tmp_path, study(tmp_path)), out)

    image = nib.load(out)
    assert image.shape == (96, 80, 5, 3)
    assert image.header.get_xyzt_units()[0] == "mm"
    np.testing.assert_allclose(image.header.get_zooms()[:3], (1.25, 1.5, 8.0))
    data = np.asanyarray(image.dataobj)
    for k in range(5):
        # The file position of this voxel tells which DICOM slice must be here.
        z = round(nib.affines.apply_affine(image.affine, [0, 0, k])[2] / 8)
        assert [int(data[0, 0, k, t]) for t in range(3)] == [1000 + z * 10 + t for t in range(3)]
        x, y = nib.affines.apply_affine(image.affine, [0, 0, k])[:2]
        np.testing.assert_allclose((x, y), (-10, -20), atol=1e-3)

    assert NAME.encode() not in image.header.binaryblock
    assert load_case(out, frame=0).report.status == "accept"
    assert sorted(p.name for p in tmp_path.glob("*.txt")) == []


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (lambda d: study(d)[:-1], "missing"),
        (lambda d: study(d, places=[0, 1, 2, 4, 5]), "uneven"),
        (lambda d: study(d, places=range(3)), "at least 4"),
        (lambda d: [write_slice(d / "a.dcm", 0, 0, modality="CT")], "no readable MRI"),
        (
            lambda d: (
                study(d)
                + [
                    write_slice(
                        d / f"l{z}.dcm",
                        z,
                        0,
                        orientation="0\\1\\0\\0\\0\\-1",
                        position=f"{z * 8}\\20\\30",
                    )
                    for z in range(4)
                ]
            ),
            "more than one stack",
        ),
        (lambda d: study(d) + [write_slice(d / "again.dcm", 0, 9, series="9.9")], "missing"),
    ],
)
def test_refuses_what_it_cannot_place(tmp_path, files, message):
    with pytest.raises(DicomError, match=message):
        convert(bundle(tmp_path, files(tmp_path)), tmp_path / "out.nii.gz")
    assert not (tmp_path / "out.nii.gz").exists()


def test_upload_of_a_zip_becomes_a_nifti_upload(tmp_path):
    archive = bundle(tmp_path, study(tmp_path))
    client = TestClient(create_app(tmp_path / "runs"), base_url="http://127.0.0.1")
    headers = {"content-type": "application/octet-stream"}
    info = client.post("/api/uploads", content=archive.read_bytes(), headers=headers).json()
    assert (info["slices"], info["frames"], info["units_recorded"]) == (5, 3, True)
    kept = [p.name for p in (tmp_path / "runs" / ".uploads").iterdir()]
    assert kept == [f"{info['id']}.nii.gz"]

    empty = bundle(tmp_path, [])
    response = client.post("/api/uploads", content=empty.read_bytes(), headers=headers)
    assert response.status_code == 400 and "DICOM" in response.json()["detail"]
