import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from voxtrust.evaluate import SCHEMA
from voxtrust.server import ResultFiles, create_app


@pytest.fixture
def files(tmp_path):
    files = ResultFiles(tmp_path / "r.sqlite", tmp_path / "split.csv", tmp_path / "u.csv")
    files.split.write_text(
        "patient,vendor,split\nP1,A,test_same_vendor\nP2,C,test_other_vendor\n"
        "P3,C,test_other_vendor\n"
    )
    with closing(sqlite3.connect(files.db)) as db, db:
        db.execute(SCHEMA)
        for patient, base in (("P1", 0.9), ("P2", 0.8), ("P3", 0.7)):
            for name, level, drop in (("clean", 0, 0), ("blur", 3, 0.1), ("motion", 3, 0.3)):
                row = [f"{patient}_sa.nii.gz", patient, 0, "t", name, level, 0, "m", "1", "rv"]
                row += [base - drop, 5.0, 0.5, 1, 1, 0, "", "accept", "", "m", "0", None]
                db.execute(f"INSERT INTO results VALUES ({','.join('?' * len(row))})", row)
    return files


def make_client(tmp_path, files, *replies):
    queue = list(replies)

    def transport():
        return lambda body: {"choices": [{"message": queue.pop(0)}]}

    app = create_app(tmp_path / "runs", results=files, transport=transport)
    return TestClient(app, base_url="http://127.0.0.1")


def test_results_page(tmp_path, files):
    found = make_client(tmp_path, files).get("/api/results").json()
    assert found["available"] and not found["sample"] and found["uncertainty"] == []
    assert [r["degradation"] for r in found["ranking"]] == ["motion", "blur"]
    assert found["ranking"][0]["change"] == -0.3
    motion = next(c for c in found["curves"] if c["degradation"] == "motion")
    assert [p["mean"] for p in motion["seen"]] == [0.9, 0.6]
    assert motion["unseen"][0]["patients"] == 2
    assert "P1" not in json.dumps(found)


def test_no_results_is_said_not_invented(tmp_path):
    empty = ResultFiles(tmp_path / "none.sqlite", tmp_path / "none.csv")
    found = make_client(tmp_path, empty).get("/api/results").json()
    assert found["available"] is False and "No results" in found["reason"]


def test_ask_accepts_only_json(tmp_path, files):
    client = make_client(tmp_path, files, {"content": "Not measured."})
    body = json.dumps({"question": "hi"})
    refused = client.post("/api/ask", content=body, headers={"content-type": "text/plain"})
    assert refused.status_code in (415, 422)
    assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/api/ask", json={"question": "hi"}).json()["answer"] == "Not measured."
