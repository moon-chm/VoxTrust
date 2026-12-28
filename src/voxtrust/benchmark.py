"""Run the robustness sweep over whole patient sets and summarise it per scanner vendor."""

from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from voxtrust.dataset import audit_case, read_cases
from voxtrust.evaluate import Segmenter, evaluate_case
from voxtrust.metrics import bootstrap_interval

TEST_SETS = ("test_same_vendor", "test_other_vendor")
METRICS = ("dice", "hd95_mm", "nsd", "volume_error_ml")


def read_split(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["patient"]: row["split"] for row in csv.DictReader(stream)}


def run_benchmark(
    root: Path,
    split_path: Path,
    db_path: Path,
    segmenter: Segmenter,
    model: dict,
    sets: tuple[str, ...] = TEST_SETS,
    progress: Callable[[str], None] = lambda _: None,
    **sweep,
) -> list[str]:
    """Evaluate ED and ES of every patient in the sets. Safe to stop and start again.

    Returns a message for every frame that could not be evaluated; the others continue.
    """
    split = read_split(split_path)
    cases = {c.patient: c for c in read_cases(root)}
    patients = sorted(p for p, name in split.items() if name in sets)
    if not patients:
        raise ValueError(f"No patients in {sets}")

    failures = []
    for number, patient in enumerate(patients, 1):
        case = audit_case(cases[patient])
        if case.problems:
            failures.append(f"{patient}: {'; '.join(case.problems)}")
            continue
        for phase, frame in (("ED", case.ed), ("ES", case.es)):
            progress(f"{number}/{len(patients)} {patient} {phase}")
            try:
                evaluate_case(
                    case.image,
                    case.truth,
                    db_path,
                    segmenter,
                    frame=frame,
                    done=model,
                    units_mm=True,  # M&Ms records no unit; its spacings are millimetres
                    **sweep,
                )
            except (ValueError, OSError) as error:
                failures.append(f"{patient} {phase}: {error}")
    return failures


def summarise(db_path: Path, split_path: Path, out_path: Path) -> int:
    """One line per set, vendor, degradation, level, structure and model.

    ED and ES are averaged first, so the patient is the unit of the confidence interval.
    "missing" counts patients without a value; they are never filled in.
    """
    with split_path.open(newline="", encoding="utf-8") as stream:
        split = {row["patient"]: (row["split"], row["vendor"]) for row in csv.DictReader(stream)}
    grouped: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with closing(sqlite3.connect(db_path)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute("SELECT * FROM results"):
            patient = row["source"].removesuffix("_sa.nii.gz")
            if patient not in split:
                continue
            fields = ("degradation", "level", "structure", "model", "revision")
            key = (*split[patient], *(row[f] for f in fields))
            grouped[key][patient].append(dict(row))

    header = ["set", "vendor", "degradation", "level", "structure", "model", "revision", "patients"]
    for metric in METRICS:
        header += [f"{metric}_mean", f"{metric}_low", f"{metric}_high", f"{metric}_missing"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for key, patients in sorted(grouped.items()):
            line = [*key, len(patients)]
            for metric in METRICS:
                line += _statistics(patients, metric)
            writer.writerow(line)
    return len(grouped)


def _statistics(patients: dict[str, list[dict]], metric: str) -> list:
    values = []
    for patient in sorted(patients):
        found = [row[metric] for row in patients[patient] if row[metric] is not None]
        if found:
            values.append(sum(found) / len(found))
    missing = len(patients) - len(values)
    if len(values) < 2:
        mean = round(values[0], 4) if values else ""
        return [mean, "", "", missing]
    return [*(round(v, 4) for v in bootstrap_interval(values)), missing]
