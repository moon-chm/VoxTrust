"""Write made-up results to outputs/sample, to look at the pages before real results exist.

The model is named "sample/made-up", and the pages say so. Nothing here comes from a scan.
"""

import csv
import random
import sqlite3
from contextlib import closing
from pathlib import Path

from voxtrust.degrade import DEGRADATIONS, LEVELS
from voxtrust.evaluate import SCHEMA
from voxtrust.reconstruct import LABELS

OUT = Path(__file__).resolve().parents[1] / "outputs" / "sample"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    random_ = random.Random(0)
    patients = [(f"S{i:02d}", "A" if i < 12 else "C" if i < 18 else "D") for i in range(24)]
    with (OUT / "split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patient", "vendor", "split"])
        for patient, vendor in patients:
            name = "test_same_vendor" if vendor == "A" else "test_other_vendor"
            writer.writerow([patient, vendor, name])

    (OUT / "results.sqlite").unlink(missing_ok=True)
    versions = [("clean", 0)] + [(d, n) for d in DEGRADATIONS for n in LEVELS]
    with closing(sqlite3.connect(OUT / "results.sqlite")) as db, db:
        db.execute(SCHEMA)
        for patient, vendor in patients:
            ability = random_.gauss(0, 0.03) - (0.05 if vendor != "A" else 0)
            for label, structure in enumerate(LABELS.values()):
                start = (0.91, 0.81, 0.86)[label] + ability
                for degradation, level in versions:
                    strength = 0.01 + 0.006 * (list(DEGRADATIONS).index(degradation) % 5
                                               if level else 0)  # fmt: skip
                    dice = start - strength * level * (0.6 + 0.12 * level) + random_.gauss(0, 0.02)
                    dice = min(0.99, max(0.05, dice))
                    row = (
                        f"{patient}_sa.nii.gz", patient, 0, "t", degradation, level, 0,
                        "sample/made-up", "0", structure, dice, 3 + 30 * (1 - dice),
                        max(0, dice - 0.08), 100.0, 100.0, 40 * (0.85 - dice), "", "accept", "",
                        "none", "sample", None,
                    )  # fmt: skip
                    db.execute(f"INSERT INTO results VALUES ({','.join('?' * len(row))})", row)
    print(f"Made-up results written to {OUT}")


if __name__ == "__main__":
    main()
