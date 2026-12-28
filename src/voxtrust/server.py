"""Local API over stored runs, results and uploads, plus the built web app.

Scans are patient data, so the server listens on this machine only and rejects other host names.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from voxtrust.assistant import Transport, ask, transport_from_environment
from voxtrust.evidence import Evidence, QueryError
from voxtrust.pipeline import Segmenter
from voxtrust.reconstruct import LABELS
from voxtrust.results import page, uncertainty_rows
from voxtrust.segment import segment
from voxtrust.uploads import add_upload_routes

CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
CASE_FILES = {"image.nii.gz", "mask.nii.gz", "disagreement.nii.gz"} | {
    f"{name}.obj" for name in LABELS.values()
}
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]


@dataclass
class ResultFiles:
    db: Path = Path("outputs/results.sqlite")
    split: Path = Path("data/split.csv")
    uncertainty: Path = Path("outputs/uncertainty.csv")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def create_app(
    runs_dir: Path,
    web_dir: Path | None = None,
    results: ResultFiles | None = None,
    transport: Callable[[], Transport] = transport_from_environment,
    segmenter: Segmenter = segment,
    familiar: Path | None = None,
) -> FastAPI:
    results = results or ResultFiles()
    app = FastAPI(title="VoxTrust", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    add_upload_routes(app, runs_dir, segmenter, familiar)

    def case_dir(case_id: str) -> Path:
        folder = runs_dir / case_id
        if not CASE_ID.fullmatch(case_id) or not (folder / "report.json").is_file():
            raise HTTPException(404, "No such case")
        return folder

    def read_case(case_id: str) -> dict:
        folder = case_dir(case_id)
        try:
            record = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise HTTPException(500, f"Report of {case_id} cannot be read") from error
        files = sorted(name for name in CASE_FILES if (folder / name).is_file())
        return {**record, "id": case_id, "files": files}

    @app.get("/api/cases")
    def cases() -> list[dict]:
        if not runs_dir.is_dir():
            return []
        found = []
        for folder in sorted(runs_dir.iterdir()):
            if CASE_ID.fullmatch(folder.name) and (folder / "report.json").is_file():
                try:
                    status = read_case(folder.name)["gate"]["status"]
                except (HTTPException, KeyError, TypeError):
                    status = "unreadable"
                found.append({"id": folder.name, "status": status})
        return found

    @app.get("/api/cases/{case_id}")
    def case(case_id: str) -> dict:
        return read_case(case_id)

    @app.get("/api/cases/{case_id}/files/{name}")
    def case_file(case_id: str, name: str) -> FileResponse:
        path = case_dir(case_id) / name
        if name not in CASE_FILES or not path.is_file():
            raise HTTPException(404, "No such file")
        return FileResponse(path, media_type="application/octet-stream")

    cached: dict = {}

    def evidence() -> Evidence:
        """Reloaded only when the results file changes."""
        stamp = results.db.stat().st_mtime_ns if results.db.is_file() else None
        if cached.get("stamp") != stamp or "evidence" not in cached:
            cached.update(stamp=stamp, evidence=Evidence(results.db, results.split), pages={})
        return cached["evidence"]

    @app.get("/api/results")
    def result_page(
        metric: str = "dice",
        structure: str = "rv",
        vendor: str | None = None,
        level: int = 3,
        model: str | None = None,
    ) -> dict:
        try:
            data = evidence()  # clears the saved pages when the results change
            choice = (metric, structure, vendor, level, model)
            if choice not in cached["pages"]:
                cached["pages"][choice] = page(data, *choice)
            found = cached["pages"][choice]
        except (QueryError, OSError) as error:
            return {"available": False, "reason": str(error)}
        rows = uncertainty_rows(results.uncertainty, structure, found["model"])
        return {"available": True, **found, "uncertainty": rows}

    @app.post("/api/ask")
    def assistant(body: Question, request: Request) -> dict:
        # Another website can post a form to localhost, but not JSON without permission.
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise HTTPException(415, "Send JSON")
        try:
            answer = ask(body.question, evidence(), transport())
        except (QueryError, RuntimeError, OSError) as error:
            raise HTTPException(503, str(error)) from None
        rows = [r for result in answer.results for r in result.get("ranking", [result])]
        keys = ("run_id", "metric", "structure", "set", "degradation", "level", "mean", "patients")
        sources = {
            r["run_id"]: {**{k: r[k] for k in keys}, "change": "comparison" in r}
            for r in rows
            if "run_id" in r
        }
        return {
            "answer": answer.text,
            "sources": list(sources.values()),
            "warnings": answer.warnings,
        }

    if web_dir is not None and web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app
