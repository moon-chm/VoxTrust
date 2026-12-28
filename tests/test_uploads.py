import nibabel as nib
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from helpers import make_data, make_image, save

from voxtrust.server import create_app
from voxtrust.uploads import add_upload_routes

OCTETS = {"content-type": "application/octet-stream"}


def fake_segmenter(image_path, mask_path):
    image = nib.load(image_path)
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask[30:60, 30:60, 2:8] = 1
    nib.save(nib.Nifti1Image(mask, image.affine), mask_path)
    return {"model": "fake"}


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "runs", segmenter=fake_segmenter)
    return TestClient(app, base_url="http://127.0.0.1")


def send(client, tmp_path, image):
    content = save(image, tmp_path / "scan.nii.gz").read_bytes()
    return client.post("/api/uploads", content=content, headers=OCTETS)


def test_upload_then_run_appears_as_a_case(client, tmp_path):
    data = np.stack([make_data(), make_data()], axis=-1)
    info = send(client, tmp_path, make_image(data)).json()
    assert (info["dimensions"], info["slices"], info["frames"]) == (4, 10, 2)

    done = client.post(f"/api/uploads/{info['id']}/run", json={"frame": 1}).json()
    assert done["status"] != "refuse"
    assert client.get("/api/cases").json() == [{"id": info["id"], "status": done["status"]}]
    assert not list((tmp_path / "runs" / ".uploads").iterdir())


def test_refused_scan_leaves_nothing_behind(client, tmp_path):
    info = send(client, tmp_path, make_image(np.zeros((96, 96, 10), dtype=np.int16))).json()
    done = client.post(f"/api/uploads/{info['id']}/run", json={}).json()
    assert done["status"] == "refuse" and done["findings"]
    assert client.get("/api/cases").json() == []


def test_other_files_are_rejected(client, tmp_path):
    response = client.post("/api/uploads", content=b"not a scan" * 100, headers=OCTETS)
    assert response.status_code == 400
    assert not list((tmp_path / "runs" / ".uploads").iterdir())


def test_forms_from_other_sites_are_rejected(client):
    assert client.post("/api/uploads", files={"f": ("a.nii", b"x")}).status_code == 415
    url = "/api/uploads/upload-20260101-000000-abcd/run"
    assert client.post(url, content="{}", headers={"content-type": "text/plain"}).status_code != 200


def test_size_limit(tmp_path):
    app = FastAPI()
    add_upload_routes(app, tmp_path, fake_segmenter, max_bytes=10)
    response = TestClient(app).post("/api/uploads", content=b"x" * 11, headers=OCTETS)
    assert response.status_code == 413
    assert not list((tmp_path / ".uploads").iterdir())


def test_failed_model_keeps_the_upload_for_retry(tmp_path):
    def broken(image_path, mask_path):
        raise RuntimeError("out of memory")

    app = create_app(tmp_path / "runs", segmenter=broken)
    client = TestClient(app, base_url="http://127.0.0.1")
    info = send(client, tmp_path, make_image()).json()
    for _ in range(2):  # still there, and the lock was released
        assert client.post(f"/api/uploads/{info['id']}/run", json={}).status_code == 500
    assert client.get("/api/cases").json() == []
    assert client.delete(f"/api/uploads/{info['id']}").status_code == 200
