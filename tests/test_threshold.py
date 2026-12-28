import sqlite3
from contextlib import closing

import pytest

from voxtrust.evaluate import SCHEMA
from voxtrust.evidence import QueryError
from voxtrust.pipeline import check_agreement
from voxtrust.report import Report, Status
from voxtrust.threshold import calibrate, check, choose


def test_choose_takes_the_lowest_threshold_that_holds():
    confidence = [0.9, 0.8, 0.7, 0.6, 0.0]
    failed = [False, False, False, True, True]
    assert choose(confidence, failed, 0.0) == 0.7
    assert choose(confidence, failed, 0.25) == 0.6
    assert choose(confidence, failed, 0.9) == 0.6  # a structure nobody found is never trusted
    assert choose([0.9, 0.5], [True, False], 0.0) is None
    assert choose([0.8, 0.8], [False, True], 0.0) is None  # ties cannot be split


def write(tmp_path):
    db_path, split = tmp_path / "r.sqlite", tmp_path / "split.csv"
    split.write_text("patient,vendor,split\ncal,A,calibration\nnew,C,test_other_vendor\n")
    cases = {"cal": [(0.9, 0.95), (0.5, 0.6)], "new": [(0.9, 0.97), (0.3, 0.96), (0.2, None)]}
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(SCHEMA)
        for patient, values in cases.items():
            for level, (dice, agreement) in enumerate(values):
                row = [f"{patient}_sa.nii.gz", patient, 0, "t", "blur", level, 0, "x/ensemble5"]
                row += ["abc", "rv", dice, None, None, 1, 1, 0, "", "review", "", "m", "0"]
                db.execute(f"INSERT INTO results VALUES ({','.join('?' * 22)})", [*row, agreement])
    return db_path, split


def test_calibration_uses_only_calibration_patients(tmp_path):
    db, split = write(tmp_path)
    out = tmp_path / "t.json"
    found = calibrate(db, split, out)
    assert found["structures"]["rv"]["threshold"] == 0.95 and found["patients"] == 1
    with pytest.raises(QueryError, match="chosen once"):
        calibrate(db, split, out)
    (line,) = check(db, split, out)
    assert (line["cases"], line["failures"], line["failures_caught"]) == (3, 2, 1)
    assert line["failure_share_among_trusted"] == 0.5  # worse than on calibration, and shown


def test_gate_four():
    thresholds = {"revision": "abc", "structures": {"rv": {"threshold": 0.9}}}
    report = Report()
    check_agreement({"revision": "abc", "agreement": {"rv": 0.95}}, thresholds, report)
    assert report.status is Status.ACCEPT
    check_agreement({"revision": "abc", "agreement": {"rv": 0.5}}, thresholds, report)
    assert report.codes == {"low_agreement"}
    with pytest.raises(ValueError, match="different model"):
        check_agreement({"revision": "zzz", "agreement": {}}, thresholds, report)
