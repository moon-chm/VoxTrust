"""The agreement value below which an ensemble's outline is not trusted.

Chosen on the calibration patients only: the lowest value at which no more than a set share of the
trusted outlines failed. It is then applied unchanged; `check` measures how it holds up.
This is an observed share on a small set of patients, not a guarantee for a new scan.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from voxtrust.evidence import Evidence, QueryError

CALIBRATION = "calibration"
FAILED_BELOW = 0.7
MAX_FAILURE_SHARE = 0.05


def choose(confidence: list[float], failed: list[bool], max_share: float) -> float | None:
    """Lowest threshold whose trusted cases (confidence >= it) fail at most `max_share`.

    None if no threshold manages that. Zero confidence (structure not found) is never trusted.
    """
    pairs = sorted(zip(confidence, failed, strict=True), reverse=True)
    best, failures = None, 0
    for index, (value, bad) in enumerate(pairs):
        failures += bad
        last_of_tie = index + 1 == len(pairs) or pairs[index + 1][0] != value
        if value > 0 and last_of_tie and failures / (index + 1) <= max_share:
            best = float(value)
    return best


def calibrate(
    db_path: Path,
    split_path: Path,
    out_path: Path,
    failed_below: float = FAILED_BELOW,
    max_share: float = MAX_FAILURE_SHARE,
) -> dict:
    """Write one threshold per structure. Refuses to replace an existing file."""
    if not 0 <= max_share < 1 or not 0 < failed_below <= 1:
        raise QueryError("Need 0 <= max share < 1 and 0 < failure Dice <= 1")
    if out_path.exists():
        raise QueryError(f"{out_path} exists. Thresholds are chosen once; delete it to redo")
    rows = [r for r in _ensemble_rows(db_path, split_path) if r["set"] == CALIBRATION]
    if not rows:
        raise QueryError("No calibration results. Benchmark with --sets calibration first")
    models = sorted({r["run"] for r in rows})
    if len(models) > 1:
        raise QueryError(f"Results hold several ensembles: {models}")

    structures = {}
    for structure in sorted({r["structure"] for r in rows}):
        used = [r for r in rows if r["structure"] == structure]
        confidence = np.array([_confidence(r) for r in used])
        failed = np.array([r["dice"] < failed_below for r in used])
        value = choose(confidence.tolist(), failed.tolist(), max_share)
        trusted = confidence >= value if value is not None else np.zeros(len(used), bool)
        structures[structure] = {
            "threshold": value,
            "cases": len(used),
            "failures": int(failed.sum()),
            "trusted_share": round(float(trusted.mean()), 4),
            "failure_share_among_trusted": (
                round(float(failed[trusted].mean()), 4) if trusted.any() else None
            ),
        }
    chosen = {
        "model": used[0]["model"],
        "revision": used[0]["revision"],
        "failed_below": failed_below,
        "max_failure_share": max_share,
        "patients": len({r["patient"] for r in rows}),
        "structures": structures,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as stream:
        json.dump(chosen, stream, indent=2)
    return chosen


def check(db_path: Path, split_path: Path, thresholds_path: Path) -> list[dict]:
    """How the chosen thresholds behave on the other sets, per scanner maker."""
    chosen = load(thresholds_path)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in _ensemble_rows(db_path, split_path):
        if row["set"] != CALIBRATION and row["revision"] == chosen["revision"]:
            groups[(row["set"], row["vendor"], row["structure"])].append(row)
    if not groups:
        raise QueryError("No results from the ensemble the thresholds were chosen for")

    lines = []
    for (set_name, vendor, structure), rows in sorted(groups.items()):
        value = chosen["structures"].get(structure, {}).get("threshold")
        failed = np.array([r["dice"] < chosen["failed_below"] for r in rows])
        trusted = np.array([value is not None and _confidence(r) >= value for r in rows])
        lines.append(
            {
                "set": set_name,
                "vendor": vendor,
                "structure": structure,
                "cases": len(rows),
                "trusted_share": round(float(trusted.mean()), 4),
                "failure_share_among_trusted": (
                    round(float(failed[trusted].mean()), 4) if trusted.any() else ""
                ),
                "failures": int(failed.sum()),
                "failures_caught": int((failed & ~trusted).sum()),
            }
        )
    return lines


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise QueryError(f"Cannot read thresholds from {path}: {error}") from None


def _confidence(row: dict) -> float:
    return 0.0 if row["agreement"] is None else row["agreement"]


def _ensemble_rows(db_path: Path, split_path: Path) -> list[dict]:
    rows = Evidence(db_path, split_path).rows
    return [r for r in rows if "/ensemble" in r["model"] and r["dice"] is not None]
