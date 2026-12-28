"""Upload a scan from the browser and run it through the pipeline.

The file is written under `<runs>/.uploads` with a generated name (the user's file name, which may
hold a patient name, is never sent) and deleted once it has been processed.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import secrets
import shutil
import threading
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from voxtrust.dicom import DicomError, convert
from voxtrust.loader import read_raw_header
from voxtrust.pictures import MAX_SLICES, PictureError, stack
from voxtrust.pipeline import Segmenter, is_refused, run_case
from voxtrust.report import Report
from voxtrust.segment import segment

UPLOAD_ID = re.compile(r"upload-\d{8}-\d{6}-[0-9a-f]{4}")
MAX_BYTES = 500 * 1024 * 1024
MAX_PICTURE_CHARS = 7 * 1024 * 1024  # a 5 MB picture as base64


class RunRequest(BaseModel):
    frame: int | None = Field(default=None, ge=0)
    units_mm: bool = False


class Pictures(BaseModel):
    """Base64 pictures in slice order. JSON, so another website cannot post them here."""

    images: list[str] = Field(max_length=MAX_SLICES)
    pixel_mm: float = Field(ge=0.1, le=5)
    gap_mm: float = Field(ge=1, le=30)


def add_upload_routes(
    app: FastAPI,
    runs_dir: Path,
    segmenter: Segmenter = segment,
    familiar_path: Path | None = None,
    max_bytes: int = MAX_BYTES,
) -> None:
    folder = runs_dir / ".uploads"  # the leading dot keeps it out of the case list
    shutil.rmtree(folder, ignore_errors=True)  # left over from an earlier session
    busy = threading.Lock()

    def require(request: Request, content_type: str) -> None:
        # Another website cannot send these types to localhost without permission.
        if request.headers.get("content-type", "").split(";")[0] != content_type:
            raise HTTPException(415, f"Send {content_type}")

    def find(upload_id: str) -> Path:
        if UPLOAD_ID.fullmatch(upload_id):
            for suffix in (".nii.gz", ".nii"):
                path = folder / f"{upload_id}{suffix}"
                if path.is_file():
                    return path
        raise HTTPException(404, "No such upload. Choose the file again.")

    def new_id() -> str:
        return f"upload-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"

    def describe(upload_id: str, path: Path) -> dict:
        report = Report()
        header = read_raw_header(path, report)
        if header is None:
            path.unlink()
            raise HTTPException(400, "This is not a NIfTI file (.nii or .nii.gz)")
        ndim = int(header["dim"][0])
        return {
            "id": upload_id,
            "dimensions": ndim,
            "slices": int(header["dim"][3]),
            "frames": int(header["dim"][4]) if ndim == 4 else None,
            "units_recorded": header.get_xyzt_units()[0] != "unknown",
        }

    @app.post("/api/uploads")
    async def upload(request: Request) -> dict:
        require(request, "application/octet-stream")
        upload_id = new_id()
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / f"{upload_id}.part"
        size, start = 0, b""
        try:
            with part.open("wb") as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > max_bytes:
                        raise HTTPException(413, f"File is over {max_bytes // 2**20} MB")
                    start = (start + chunk)[:2] if len(start) < 2 else start
                    stream.write(chunk)
            if start == b"PK":  # a zip of DICOM files
                path = folder / f"{upload_id}.nii.gz"
                try:
                    await run_in_threadpool(convert, part, path)
                except DicomError as error:
                    raise HTTPException(400, str(error)) from None
            else:
                suffix = ".nii.gz" if start == b"\x1f\x8b" else ".nii"
                path = part.replace(folder / f"{upload_id}{suffix}")
        finally:
            part.unlink(missing_ok=True)

        return describe(upload_id, path)

    @app.post("/api/pictures")
    def pictures(body: Pictures, request: Request) -> dict:
        require(request, "application/json")
        if any(len(image) > MAX_PICTURE_CHARS for image in body.images):
            raise HTTPException(413, "Each picture must be under 5 MB")
        upload_id = new_id()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{upload_id}.nii.gz"
        try:
            content = [base64.b64decode(image, validate=True) for image in body.images]
            stack(content, body.pixel_mm, body.gap_mm, path)
        except (binascii.Error, PictureError) as error:
            raise HTTPException(400, str(error)) from None
        return describe(upload_id, path)

    @app.delete("/api/uploads/{upload_id}")
    def discard(upload_id: str) -> dict:
        find(upload_id).unlink()
        return {}

    @app.post("/api/uploads/{upload_id}/run")
    def run(upload_id: str, body: RunRequest, request: Request) -> dict:
        require(request, "application/json")
        path = find(upload_id)
        out_dir = runs_dir / upload_id
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "Another scan is being processed. Try again when it is done.")
        try:
            familiar = None
            if familiar_path is not None and familiar_path.is_file():
                familiar = json.loads(familiar_path.read_text(encoding="utf-8"))
            record = run_case(
                path, out_dir, body.frame, segmenter, familiar=familiar, units_mm=body.units_mm
            )
        except Exception as error:  # keep the upload so the user can try again
            shutil.rmtree(out_dir, ignore_errors=True)
            raise HTTPException(500, f"The scan could not be processed: {error}") from error
        finally:
            busy.release()

        path.unlink()
        if is_refused(record):
            shutil.rmtree(out_dir)  # nothing to view
        return {
            "id": upload_id,
            "status": record["gate"]["status"],
            "findings": record["gate"]["findings"],
        }
