"""Questions the assistant may ask of the results. All arithmetic happens here, not in the model.

Only aggregates over patients leave this module: no patient identifiers, images or file names.
Every answer carries a run ID derived from the query and the rows behind it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from voxtrust.metrics import bootstrap_interval

METRICS = ("dice", "hd95_mm", "nsd", "volume_error_ml")
CONDITION = ("run", "structure", "set", "degradation", "level")
HIGHER_IS_BETTER = {"dice": True, "nsd": True, "hd95_mm": False, "volume_error_ml": None}


class QueryError(ValueError):
    """The question cannot be answered from the stored results."""


class Evidence:
    def __init__(self, db_path: Path, split_path: Path):
        if not db_path.is_file():
            raise QueryError(f"No results at {db_path}. Run 'voxtrust benchmark' first.")
        with split_path.open(newline="", encoding="utf-8") as stream:
            split = {r["patient"]: (r["split"], r["vendor"]) for r in csv.DictReader(stream)}
        with closing(sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = [dict(r) for r in db.execute("SELECT * FROM results")]
        self.rows = []
        for row in rows:
            patient = row["source"].removesuffix("_sa.nii.gz")
            if patient in split:
                set_name, vendor = split[patient]
                model = f"{row['model']}@{row['revision']}"
                self.rows.append(
                    {**row, "patient": patient, "set": set_name, "vendor": vendor, "run": model}
                )
        if not self.rows:
            raise QueryError("The results contain no patients from the split")
        # Queries ask for one condition at a time; grouping once avoids a scan per query.
        self._by_condition: dict[tuple, list[dict]] = {}
        for row in self.rows:
            self._by_condition.setdefault(tuple(row[k] for k in CONDITION), []).append(row)
        self._known = self._describe()

    def describe(self) -> dict:
        return self._known

    def _describe(self) -> dict:
        def values(key: str) -> list:
            return sorted({r[key] for r in self.rows})

        patients = {(r["set"], r["vendor"], r["patient"]) for r in self.rows}
        counts: dict[str, int] = {}
        for set_name, vendor, _ in patients:
            key = f"{set_name} vendor {vendor}"
            counts[key] = counts.get(key, 0) + 1
        return {
            "sets": values("set"),
            "vendors": values("vendor"),
            "degradations": values("degradation"),
            "levels": values("level"),
            "structures": values("structure"),
            "models": values("run"),
            "metrics": list(METRICS),
            "patients": dict(sorted(counts.items())),
        }

    def metric(
        self,
        metric: str,
        structure: str,
        set_name: str,
        degradation: str = "clean",
        level: int = 0,
        vendor: str | None = None,
        model: str | None = None,
    ) -> dict:
        """Mean over patients (ED and ES averaged first) with a 95% bootstrap interval."""
        query = self._query(metric, structure, set_name, degradation, level, vendor, model)
        values, total = self._per_patient(query)
        return self._result(query, values, total)

    def change_from_clean(
        self,
        metric: str,
        structure: str,
        set_name: str,
        degradation: str,
        level: int,
        vendor: str | None = None,
        model: str | None = None,
    ) -> dict:
        """Paired difference, degraded minus clean, over patients measured in both."""
        query = self._query(metric, structure, set_name, degradation, level, vendor, model)
        degraded, total = self._per_patient(query)
        clean, _ = self._per_patient({**query, "degradation": "clean", "level": 0})
        both = sorted(degraded.keys() & clean.keys())
        if not both:
            raise QueryError("No patient has this value both clean and degraded")
        differences = {p: degraded[p] - clean[p] for p in both}
        return self._result({**query, "comparison": "degraded minus clean"}, differences, total)

    def rank_degradations(
        self,
        metric: str,
        structure: str,
        set_name: str,
        level: int,
        vendor: str | None = None,
        model: str | None = None,
    ) -> dict:
        """Degradations at one level, the most harmful first."""
        if HIGHER_IS_BETTER.get(metric) is None:
            raise QueryError("Ranking needs dice, nsd or hd95_mm")
        names = sorted({r["degradation"] for r in self.rows} - {"clean"})
        results, skipped = [], []
        for name in names:
            try:
                results.append(
                    self.change_from_clean(metric, structure, set_name, name, level, vendor, model)
                )
            except QueryError:
                skipped.append(name)
        if not results:
            raise QueryError(f"No degradation has results at level {level}")
        results.sort(key=lambda r: r["mean"], reverse=not HIGHER_IS_BETTER[metric])
        return {"ranking": results, "not_measured": skipped}

    def _query(self, metric, structure, set_name, degradation, level, vendor, model) -> dict:
        if metric not in METRICS:
            raise QueryError(f"Unknown metric '{metric}'. Use one of {list(METRICS)}")
        known = self.describe()
        for value, key in (
            (structure, "structures"),
            (set_name, "sets"),
            (degradation, "degradations"),
            (level, "levels"),
        ):
            if value not in known[key]:
                raise QueryError(f"Not measured: {value!r}. Available {key}: {known[key]}")
        if vendor is not None and vendor not in known["vendors"]:
            raise QueryError(f"Not measured: vendor {vendor!r}. Available: {known['vendors']}")
        if model is None:
            if len(known["models"]) > 1:
                raise QueryError(f"Choose a model: {known['models']}")
            model = known["models"][0]
        elif model not in known["models"]:
            raise QueryError(f"Unknown model. Available: {known['models']}")
        return {
            "metric": metric,
            "structure": structure,
            "set": set_name,
            "degradation": degradation,
            "level": level,
            "vendor": vendor,
            "model": model,
        }

    def _per_patient(self, query: dict) -> tuple[dict[str, float], int]:
        found: dict[str, list[float]] = {}
        patients = set()
        condition = (query["model"], *(query[k] for k in CONDITION[1:]))
        for row in self._by_condition.get(condition, []):
            if query["vendor"] in (None, row["vendor"]):
                patients.add(row["patient"])
                if row[query["metric"]] is not None:
                    found.setdefault(row["patient"], []).append(row[query["metric"]])
        if not patients:
            raise QueryError("Not measured: no results match this query")
        return {p: sum(v) / len(v) for p, v in found.items()}, len(patients)

    def _result(self, query: dict, values: dict[str, float], total: int) -> dict:
        ordered = [values[p] for p in sorted(values)]
        if not ordered:
            raise QueryError("Not measured: the metric could not be computed for any patient")
        if len(ordered) > 1:
            mean, low, high = (round(v, 3) for v in bootstrap_interval(ordered))
        else:
            mean, low, high = round(ordered[0], 3), None, None
        payload = json.dumps([query, sorted(values.items())], sort_keys=True)
        return {
            "run_id": "R-" + hashlib.sha256(payload.encode()).hexdigest()[:8],
            **query,
            "mean": mean,
            "ci95_low": low,
            "ci95_high": high,
            "patients": len(ordered),
            "patients_without_value": total - len(ordered),
        }
