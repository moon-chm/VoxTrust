"""Does disagreement between models predict bad outlines, and does it beat the rule checks?

One row of input is one structure of one version (patient, frame, degradation, level). Intervals
resample patients, not versions, because versions of one patient are not independent.
"Failed" means Dice below a fixed value; choose it before looking at the results.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from voxtrust.evidence import Evidence, QueryError
from voxtrust.uncertainty import failure_auroc, risk_coverage

FAILED_BELOW = 0.7
REJECTED = (0.1, 0.2)
HEADER = [
    "set", "vendor", "condition", "structure", "model", "failed_below", "patients", "cases",
    "failures", "not_found", "no_dice",
    "agreement_auroc", "agreement_auroc_low", "agreement_auroc_high",
    "rules_auroc", "cases_flagged_by_rules", "failures_caught_by_rules",
    "failures_caught_by_agreement",
    "error_all", "error_rejecting_10pct", "error_rejecting_20pct",
]  # fmt: skip


def analyse(
    db_path: Path,
    split_path: Path,
    out_path: Path,
    failed_below: float = FAILED_BELOW,
    resamples: int = 1000,
) -> int:
    """Write one line per set, vendor, condition, structure and ensemble. Returns the count."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in Evidence(db_path, split_path).rows:
        if "/ensemble" not in row["model"]:
            continue
        key = (row["set"], row["vendor"], row["structure"], row["run"])
        groups[(*key, "all versions")].append(row)
        if row["degradation"] == "clean":
            groups[(*key, "clean only")].append(row)
    if not groups:
        raise QueryError("No ensemble results. Benchmark with --folds 0 1 2 3 4 first.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, HEADER)
        writer.writeheader()
        for (set_name, vendor, structure, model, condition), rows in sorted(groups.items()):
            writer.writerow(
                {
                    "set": set_name,
                    "vendor": vendor,
                    "condition": condition,
                    "structure": structure,
                    "model": model,
                    "failed_below": failed_below,
                    **_measure(rows, failed_below, resamples),
                }
            )
    return len(groups)


def _measure(rows: list[dict], failed_below: float, resamples: int) -> dict:
    used = [r for r in rows if r["dice"] is not None]
    line = {
        "patients": len({r["patient"] for r in used}),
        "cases": len(used),
        "no_dice": len(rows) - len(used),
    }
    if not used:
        return line
    # No model found the structure: there is no agreement to measure, so trust it least.
    confidence = np.array([0.0 if r["agreement"] is None else r["agreement"] for r in used])
    error = np.array([1 - r["dice"] for r in used])
    failed = np.array([r["dice"] < failed_below for r in used])
    flagged = np.array([bool(r["flags"]) for r in used])
    line.update(
        failures=int(failed.sum()),
        not_found=sum(r["agreement"] is None for r in used),
        cases_flagged_by_rules=int(flagged.sum()),
        error_all=round(float(error.mean()), 4),
    )
    coverage, risk = risk_coverage(confidence, error)
    for share in REJECTED:
        kept = max(1, round(len(used) * (1 - share)))
        line[f"error_rejecting_{share * 100:.0f}pct"] = round(float(risk[kept - 1]), 4)

    auroc = failure_auroc(confidence, failed)
    if auroc is None:
        return line  # nothing failed, or everything did: detection cannot be measured
    low, high = _interval(used, confidence, failed, resamples)
    line.update(
        agreement_auroc=round(auroc, 4),
        agreement_auroc_low=low,
        agreement_auroc_high=high,
        rules_auroc=round(failure_auroc(np.where(flagged, 0.0, 1.0), failed), 4),
        failures_caught_by_rules=int((flagged & failed).sum()),
        failures_caught_by_agreement=_caught(confidence, failed, int(flagged.sum())),
    )
    return line


def _caught(confidence: np.ndarray, failed: np.ndarray, rejected: int) -> float:
    """Failures among the `rejected` least agreed cases: the same budget the rules used."""
    kept = len(failed) - rejected
    if not kept:
        return float(failed.sum())
    _, share_failed = risk_coverage(confidence, failed)
    return round(float(failed.sum() - share_failed[kept - 1] * kept), 1)


def _interval(rows, confidence, failed, resamples: int) -> tuple:
    by_patient: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_patient[row["patient"]].append(index)
    clusters = [np.array(by_patient[p]) for p in sorted(by_patient)]
    if len(clusters) < 2:
        return "", ""
    rng = np.random.default_rng(0)
    values = []
    for _ in range(resamples):
        chosen = np.concatenate(
            [clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]
        )
        value = failure_auroc(confidence[chosen], failed[chosen])
        if value is not None:
            values.append(value)
    if not values:
        return "", ""
    return tuple(round(float(v), 4) for v in np.percentile(values, [2.5, 97.5]))
