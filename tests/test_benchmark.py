import csv

import nibabel as nib
import numpy as np
from test_dataset import add_case, write_table

from voxtrust.benchmark import run_benchmark, summarise

MODEL = {"model": "fake", "revision": "1"}


def test_sweep_resumes_and_summarises_per_vendor(tmp_path):
    patients = ["a1", "a2", "c1", "skip"]
    for i, patient in enumerate(patients):
        add_case(tmp_path, patient, i)
    write_table(tmp_path, [(p, "C" if p == "c1" else "A", 1, 3) for p in patients])
    split = tmp_path / "split" / "split.csv"
    split.parent.mkdir()
    split.write_text(
        "patient,vendor,split\na1,A,test_same_vendor\na2,A,test_same_vendor\n"
        "c1,C,test_other_vendor\nskip,A,train\n"
    )
    calls = []

    def segmenter(image_path, mask_path):
        calls.append(1)
        image = nib.load(image_path)
        mask = np.zeros(image.shape, np.uint8)
        mask[20:60, 20:60, 2:6] = 1
        nib.save(nib.Nifti1Image(mask, image.affine), mask_path)
        return MODEL

    db = tmp_path / "results.sqlite"
    options = {"names": ("blur",), "levels": (1,)}
    assert run_benchmark(tmp_path, split, db, segmenter, MODEL, **options) == []
    assert len(calls) == 3 * 2 * 2  # patients, frames, clean and one degradation; no training data
    run_benchmark(tmp_path, split, db, segmenter, MODEL, **options)
    assert len(calls) == 12  # nothing is repeated

    out = tmp_path / "summary.csv"
    assert summarise(db, split, out) == 2 * 2 * 3  # vendors, versions, structures
    with out.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    pool = [r for r in rows if r["structure"] == "lv_blood_pool" and r["degradation"] == "clean"]
    assert [(r["vendor"], r["patients"]) for r in pool] == [("C", "1"), ("A", "2")]
    assert pool[0]["dice_low"] == "" and pool[1]["dice_low"] != ""  # no interval for one patient
    rv = next(r for r in rows if r["structure"] == "rv" and r["vendor"] == "A")
    assert rv["hd95_mm_mean"] == "" and rv["hd95_mm_missing"] == "2"
