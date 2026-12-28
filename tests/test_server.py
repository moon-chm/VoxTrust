import json

import pytest
from fastapi.testclient import TestClient

from voxtrust.server import create_app


@pytest.fixture
def client(tmp_path):
    case = tmp_path / "runs" / "case01"
    case.mkdir(parents=True)
    (case / "report.json").write_text(json.dumps({"gate": {"status": "review"}}))
    (case / "mask.nii.gz").write_bytes(b"mask")
    (case / "notes.txt").write_text("private")
    (tmp_path / "secret.txt").write_text("secret")
    return TestClient(create_app(tmp_path / "runs"), base_url="http://127.0.0.1")


def test_lists_and_reads_cases(client):
    assert client.get("/api/cases").json() == [{"id": "case01", "status": "review"}]
    assert client.get("/api/cases/case01").json()["files"] == ["mask.nii.gz"]
    assert client.get("/api/cases/case01/files/mask.nii.gz").content == b"mask"


@pytest.mark.parametrize(
    "url",
    [
        "/api/cases/missing",
        "/api/cases/case01/files/notes.txt",
        "/api/cases/case01/files/report.json",
        "/api/cases/case01/files/..%2F..%2Fsecret.txt",
        "/api/cases/..%2F/files/secret.txt",
    ],
)
def test_only_known_files_are_served(client, url):
    assert client.get(url).status_code == 404


def test_other_host_names_are_rejected(client):
    assert client.get("/api/cases", headers={"host": "attacker.example"}).status_code == 400


def test_damaged_report_does_not_break_the_list(client, tmp_path):
    (tmp_path / "runs" / "broken").mkdir()
    (tmp_path / "runs" / "broken" / "report.json").write_text("{")
    assert {"id": "broken", "status": "unreadable"} in client.get("/api/cases").json()
