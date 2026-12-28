import base64
import io

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from voxtrust.loader import load_case
from voxtrust.pictures import PictureError, stack
from voxtrust.server import create_app


def picture(value, size=(96, 80), kind="PNG", dtype=np.uint8):
    pixels = np.random.default_rng(value).integers(1, 200, size=(size[1], size[0])).astype(dtype)
    pixels[0, 0] = value
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, format=kind)
    return out.getvalue()


def test_stacks_in_order_with_typed_sizes(tmp_path):
    out = tmp_path / "out.nii.gz"
    stack([picture(v) for v in (201, 202, 203, 204)], 1.4, 9.0, out)
    image = nib.load(out)
    assert image.shape == (96, 80, 4)
    np.testing.assert_allclose(image.header.get_zooms(), (1.4, 1.4, 9.0), rtol=1e-6)
    assert np.asanyarray(image.dataobj)[0, 0].tolist() == [201, 202, 203, 204]
    report = load_case(out).report
    assert report.status == "review" and "from_pictures" in report.codes


def test_sixteen_bit_png_is_not_clipped(tmp_path):
    out = tmp_path / "out.nii.gz"
    stack([picture(v, dtype=np.uint16) for v in (3000, 3001, 3002, 3003)], 1.4, 9.0, out)
    assert np.asanyarray(nib.load(out).dataobj)[0, 0].tolist() == [3000, 3001, 3002, 3003]


@pytest.mark.parametrize(
    ("pictures", "message"),
    [
        ([picture(1)] * 3, "4 to 40"),
        ([picture(1)] * 3 + [picture(1, size=(100, 80))], "same size"),
        ([picture(1)] * 3 + [picture(1, size=(40, 40))], "64 to 1024"),
        ([picture(1)] * 3 + [b"not a picture"], "Picture 4"),
        ([picture(1)] * 3 + [picture(1, kind="BMP")], "Picture 4"),
    ],
)
def test_refuses_bad_pictures(tmp_path, pictures, message):
    with pytest.raises(PictureError, match=message):
        stack(pictures, 1.4, 9.0, tmp_path / "out.nii.gz")


def test_upload_needs_both_sizes(tmp_path):
    client = TestClient(create_app(tmp_path / "runs"), base_url="http://127.0.0.1")
    images = [base64.b64encode(picture(v)).decode() for v in (1, 2, 3, 4)]
    assert client.post("/api/pictures", json={"images": images, "pixel_mm": 1.4}).status_code == 422
    body = {"images": images, "pixel_mm": 1.4, "gap_mm": 9}
    info = client.post("/api/pictures", json=body).json()
    assert (info["slices"], info["frames"], info["units_recorded"]) == (4, None, True)
    text = client.post("/api/pictures", content="{}", headers={"content-type": "text/plain"})
    assert text.status_code != 200
