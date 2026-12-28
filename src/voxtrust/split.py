"""Fix the patient-level split once, holding two scanner vendors out completely.

The column names below are those of the M&Ms information file.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

ID_COLUMN, VENDOR_COLUMN = "External code", "Vendor"
TRAIN_VENDORS = ("A", "B")
HELD_OUT_VENDORS = ("C", "D")
# Shares of each training vendor. The rest is the same-vendor test set.
SHARES = (("train", 0.6), ("validation", 0.1), ("calibration", 0.1))


def make_split(patients: list[tuple[str, str]], seed: int = 0) -> dict[str, str]:
    """Map patient id to split. The result does not depend on the input order."""
    ids = [patient for patient, _ in patients]
    repeated = sorted(k for k, n in Counter(ids).items() if n > 1)
    if repeated:
        raise ValueError(f"Patients listed more than once: {repeated}")
    unknown = sorted({v for _, v in patients} - set(TRAIN_VENDORS + HELD_OUT_VENDORS))
    if unknown:
        raise ValueError(f"Unknown vendor codes: {unknown}")

    split = {p: "test_other_vendor" for p, v in patients if v in HELD_OUT_VENDORS}
    rng = np.random.default_rng(seed)
    for vendor in TRAIN_VENDORS:
        group = sorted(p for p, v in patients if v == vendor)
        order = [group[i] for i in rng.permutation(len(group))]
        start = 0
        for name, share in SHARES:
            count = round(share * len(group))
            split.update(dict.fromkeys(order[start : start + count], name))
            start += count
        split.update(dict.fromkeys(order[start:], "test_same_vendor"))
    return split


def write_split(patients: list[tuple[str, str]], out_path: Path, seed: int = 0) -> None:
    """Write the split once. An existing file is never replaced: test sets must not move."""
    split = make_split(patients, seed)
    vendors = dict(patients)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patient", "vendor", "split", "seed"])
        writer.writerows((p, vendors[p], split[p], seed) for p in sorted(split))


def count_split(patients: list[tuple[str, str]], seed: int = 0) -> Counter:
    split = make_split(patients, seed)
    return Counter((split[p], vendor) for p, vendor in patients)
