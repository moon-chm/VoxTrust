"""Everything the results page shows for one choice of metric, structure and scanner maker."""

from __future__ import annotations

import csv
from pathlib import Path

from voxtrust.evidence import HIGHER_IS_BETTER, METRICS, Evidence, QueryError

SEEN, UNSEEN = "test_same_vendor", "test_other_vendor"
SAMPLE_PREFIX = "sample"  # model name of made-up data; the page says so when it sees it


def page(
    evidence: Evidence,
    metric: str = "dice",
    structure: str = "rv",
    vendor: str | None = None,
    level: int = 3,
    model: str | None = None,
) -> dict:
    known = evidence.describe()
    if metric not in METRICS:
        raise QueryError(f"Unknown metric '{metric}'")
    model = model or known["models"][0]
    degradations = [d for d in known["degradations"] if d != "clean"]
    levels = sorted(n for n in known["levels"] if n)
    base = {"metric": metric, "structure": structure, "model": model}

    def point(set_name: str, degradation: str, n: int) -> dict | None:
        maker = vendor if set_name == UNSEEN else None
        try:
            found = evidence.metric(
                **base, set_name=set_name, degradation=degradation, level=n, vendor=maker
            )
        except QueryError:
            return None
        keys = ("mean", "ci95_low", "ci95_high", "patients", "patients_without_value", "run_id")
        return {key: found[key] for key in keys}

    clean = {name: point(name, "clean", 0) for name in (SEEN, UNSEEN)}
    curves = [
        {
            "degradation": d,
            "seen": [clean[SEEN], *(point(SEEN, d, n) for n in levels)],
            "unseen": [clean[UNSEEN], *(point(UNSEEN, d, n) for n in levels)],
        }
        for d in degradations
    ]

    ranking = []
    for curve in curves:
        d = curve["degradation"]
        current = point(UNSEEN, d, level)
        try:
            change = evidence.change_from_clean(
                **base, set_name=UNSEEN, degradation=d, level=level, vendor=vendor
            )["mean"]
        except QueryError:
            change = None
        ranking.append({"degradation": d, "value": current, "change": change})
    direction = HIGHER_IS_BETTER[metric]

    def harm(row: dict) -> tuple:
        if row["change"] is None:
            return (1, 0.0)  # not measured goes last
        if direction is None:
            return (0, -abs(row["change"]))
        return (0, row["change"] if direction else -row["change"])

    ranking.sort(key=harm)
    return {
        "sample": model.startswith(SAMPLE_PREFIX),
        "metric": metric,
        "structure": structure,
        "vendor": vendor,
        "level": level,
        "model": model,
        "models": known["models"],
        "vendors": sorted({r["vendor"] for r in evidence.rows if r["set"] == UNSEEN}),
        "levels": levels,
        "patients": known["patients"],
        "curves": curves,
        "ranking": ranking,
    }


def uncertainty_rows(path: Path, structure: str, model: str) -> list[dict]:
    """Lines of 'voxtrust uncertainty' output for this structure. Empty if not measured."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            r for r in csv.DictReader(stream) if r["structure"] == structure and r["model"] == model
        ]
