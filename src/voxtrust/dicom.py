"""Turn a zipped DICOM short-axis cine study into one NIfTI file.

Only geometry and pixels are carried over, so names, dates and IDs in the DICOM headers do not
reach the output. Anything that cannot be placed exactly is refused rather than guessed.
"""

from __future__ import annotations

import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

MAX_FILES = 5000
MAX_UNPACKED_BYTES = 1536 * 1024 * 1024
MIN_STACK = 4  # fewer positions than this is a localiser or a long-axis view
TOLERANCE_MM = 0.5
IN_PLANE_SHIFT_MM = 1.0


class DicomError(ValueError):
    """The message is shown to the user; it never contains anything read from patient fields."""


@dataclass
class _Slice:
    path: Path
    series: str
    position: np.ndarray  # LPS millimetres, centre of the first pixel
    orientation: np.ndarray  # row direction, then column direction
    spacing: np.ndarray  # between rows, between columns
    size: tuple[int, int]
    time: float


def convert(archive: Path, out_path: Path) -> None:
    with tempfile.TemporaryDirectory(dir=out_path.parent) as folder:
        files = _unpack(archive, Path(folder))
        slices = [found for path in files if (found := _read(path)) is not None]
        if not slices:
            raise DicomError("The zip holds no readable MRI DICOM images")
        _write(_stack(slices), out_path)


def _unpack(archive: Path, folder: Path) -> list[Path]:
    try:
        with zipfile.ZipFile(archive) as bundle:
            members = [m for m in bundle.infolist() if not m.is_dir()]
            if len(members) > MAX_FILES:
                raise DicomError(f"The zip holds more than {MAX_FILES} files")
            if sum(m.file_size for m in members) > MAX_UNPACKED_BYTES:
                raise DicomError("The zip is too large when unpacked")
            paths = []
            for number, member in enumerate(members):
                # Our own names: names inside the zip can point outside the folder.
                path = folder / f"{number:05d}.dcm"
                path.write_bytes(bundle.read(member))
                paths.append(path)
            return paths
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as error:
        raise DicomError("The zip cannot be opened (damaged or password protected)") from error


def _reader(path: Path):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    reader = sitk.ImageFileReader()
    reader.SetImageIO("GDCMImageIO")
    reader.SetFileName(str(path))
    return reader


def _read(path: Path) -> _Slice | None:
    """None for anything that is not a single MRI image with a known place in the body."""
    reader = _reader(path)
    try:
        reader.ReadImageInformation()

        def tag(key: str, default: str = "") -> str:
            return reader.GetMetaData(key).strip() if reader.HasMetaDataKey(key) else default

        if tag("0008|0060") != "MR":
            return None
        if len(reader.GetSize()) > 2 and reader.GetSize()[2] > 1:
            raise DicomError("Multi-frame (enhanced) DICOM is not supported yet")
        position = np.array(tag("0020|0032").split("\\"), dtype=float)
        orientation = np.array(tag("0020|0037").split("\\"), dtype=float)
        spacing = np.array(tag("0028|0030").split("\\"), dtype=float)
        time = float(tag("0018|1060") or tag("0020|0013") or 0)
        size = (int(tag("0028|0010")), int(tag("0028|0011")))
        series = tag("0020|000e")
    except DicomError:
        raise
    except (RuntimeError, ValueError):
        return None
    if position.shape != (3,) or orientation.shape != (6,) or spacing.shape != (2,):
        return None
    return _Slice(path, series, position, orientation, spacing, size, time)


def _stack(slices: list[_Slice]) -> list[list[_Slice]]:
    """The one stack of parallel slices, as [position][moment]."""
    groups: dict[tuple, list[_Slice]] = {}
    for item in slices:
        key = (*np.round(item.orientation, 2), *np.round(item.spacing, 3), *item.size)
        groups.setdefault(key, []).append(item)

    stacks = []
    for group in groups.values():
        normal = _axes(group[0].orientation)[2]
        places: list[list[_Slice]] = []
        for item in sorted(group, key=lambda s: float(s.position @ normal)):
            if places and abs((item.position - places[-1][0].position) @ normal) < TOLERANCE_MM:
                places[-1].append(item)
            else:
                places.append([item])
        if len(places) >= MIN_STACK:
            stacks.append(places)
    if not stacks:
        raise DicomError(f"No stack of at least {MIN_STACK} parallel slices was found")
    if len(stacks) > 1:
        raise DicomError("The zip holds more than one stack. Zip only the short-axis cine images")

    places = stacks[0]
    moments = {len(p) for p in places}
    if len(moments) != 1:
        raise DicomError("Slices have different numbers of images: some files are missing")
    for place in places:
        if len({s.series for s in place}) > 1:
            raise DicomError("A slice was scanned more than once. Keep one series per slice")
        place.sort(key=lambda s: s.time)
        if len({s.time for s in place}) != len(place):
            raise DicomError("The order of images over the heartbeat cannot be told")
    return places


def _axes(orientation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit directions along columns (i), rows (j) and slices (k), made exactly square."""
    i = orientation[:3] / np.linalg.norm(orientation[:3])
    j = orientation[3:] - (orientation[3:] @ i) * i
    j /= np.linalg.norm(j)
    k = np.cross(i, j)
    # Most M&Ms studies store slices running toward the back or the right; do the same.
    if k[1] < -1e-3 or (abs(k[1]) <= 1e-3 and k[0] > 0):
        k = -k
    return i, j, k


def _write(places: list[list[_Slice]], out_path: Path) -> None:
    import SimpleITK as sitk

    first = places[0][0]
    i, j, k = _axes(first.orientation)
    offsets = np.array([p[0].position - first.position for p in places])
    along = offsets @ k
    if np.abs(offsets - np.outer(along, k)).max() > IN_PLANE_SHIFT_MM:
        raise DicomError("Slices are shifted sideways against each other")
    gaps = np.diff(along)
    if np.ptp(gaps) > TOLERANCE_MM:
        raise DicomError("Slice spacing is uneven: a slice may be missing")

    rows, columns = first.size
    data = np.zeros((columns, rows, len(places), len(places[0])), dtype=np.float32)
    for z, place in enumerate(places):
        for t, item in enumerate(place):
            try:
                pixels = sitk.GetArrayFromImage(_reader(item.path).Execute())
            except RuntimeError as error:
                raise DicomError("An image uses a compression that cannot be read") from error
            if pixels.shape[-2:] != (rows, columns) or pixels.ndim > 3:
                raise DicomError("Only greyscale images of one size are supported")
            data[..., z, t] = pixels.reshape(rows, columns).T

    affine = np.eye(4)
    affine[:3, 0] = i * first.spacing[1]
    affine[:3, 1] = j * first.spacing[0]
    affine[:3, 2] = k * gaps.mean()
    affine[:3, 3] = first.position
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine  # DICOM is LPS, NIfTI is RAS

    if np.array_equal(data, np.round(data)) and np.abs(data).max() <= np.iinfo(np.int16).max:
        data = data.astype(np.int16)
    image = nib.Nifti1Image(data[..., 0] if data.shape[3] == 1 else data, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    image.header.set_xyzt_units("mm")
    nib.save(image, out_path)
