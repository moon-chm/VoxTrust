import csv
import sqlite3
from contextlib import closing

import pytest

from voxtrust.analysis import analyse
from voxtrust.evaluate import SCHEMA
from voxtrust.evidence import QueryError
from voxtrust.uncertainty import failure_auroc


def write(tmp_path, model):
    db_path, split = tmp_path / "results.sqlite", tmp_path / "split.csv"
    split.write_text("patient,vendor,split\np1,C,test_other_vendor\np2,C,test_other_vendor\n")
    # level: dice, agreement, rule flags
    cases = {
        0: (0.9, 0.95, ""),
        1: (0.8, 0.90, "slice_gap"),  # a false alarm of the rules
        2: (0.5, 0.60, ""),  # missed by the rules
        3: (0.0, None, "structure_missing"),
    }
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(SCHEMA)
        for patient in ("p1", "p2"):
            for level, (dice, agreement, flags) in cases.items():
                name = "clean" if level == 0 else "blur"
                row = [f"{patient}_sa.nii.gz", patient, 0, "t", name, level, 0, model, "1", "rv"]
                row += [dice, None, None, 1, 1, 0, "", "review", flags, "m", "0", agreement]
                db.execute(f"INSERT INTO results VALUES ({','.join('?' * len(row))})", row)
    return db_path, split


def test_agreement_is_compared_with_the_rules(tmp_path):
    db, split = write(tmp_path, "x/ensemble5")
    assert analyse(db, split, tmp_path / "u.csv", resamples=50) == 2
    with (tmp_path / "u.csv").open(newline="") as stream:
        rows = {r["condition"]: r for r in csv.DictReader(stream)}
    every = rows["all versions"]
    assert (every["patients"], every["cases"], every["failures"], every["not_found"]) == (
        "2", "8", "4", "2",
    )  # fmt: skip
    assert every["agreement_auroc"] == "1.0" and float(every["rules_auroc"]) == 0.5
    assert every["failures_caught_by_rules"] == "2"
    assert float(every["failures_caught_by_agreement"]) == 4  # same budget of four rejections
    assert float(every["error_rejecting_20pct"]) < float(every["error_all"])
    assert rows["clean only"]["agreement_auroc"] == ""  # no failures to detect


def test_single_model_results_are_not_analysed(tmp_path):
    db, split = write(tmp_path, "x/fold_0")
    with pytest.raises(QueryError, match="ensemble"):
        analyse(db, split, tmp_path / "u.csv")


def test_ties_count_as_half():
    assert failure_auroc([0.5, 0.5, 0.9], [True, False, False]) == 0.75
