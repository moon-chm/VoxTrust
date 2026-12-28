"""Demo segmentation with the public nnU-Net M&Ms model.

That model was trained on every M&Ms study, including the challenge test set, so scores obtained
with it on M&Ms are inflated. Use it to show the pipeline, never to report accuracy.
Its weights are CC-BY-NC-4.0 (non-commercial).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

MODEL = "mnms"


@contextmanager
def session(device: str | None = None) -> Iterator[Callable[[Path, Path], dict]]:
    """Load the model once and yield a function that segments file after file."""
    from nnunetv2.hub import load  # heavy import, and not needed to check inputs

    with load(MODEL, device=device) as model:

        def run(image_path: Path, mask_path: Path) -> dict:
            model.predict(str(image_path), output=str(mask_path))
            return model.provenance()

        yield run


def segment(image_path: Path, mask_path: Path, device: str | None = None) -> dict:
    """Write the label mask next to the image geometry and return the model provenance."""
    with session(device) as run:
        return run(image_path, mask_path)


def _final_checkpoint(folder: Path, fold: int) -> Path:
    """Only a finished training counts. Older nnU-Net versions wrote .pth files."""
    for suffix in (".safetensors", ".pth"):
        checkpoint = folder / f"fold_{fold}" / f"checkpoint_final{suffix}"
        if checkpoint.is_file():
            return checkpoint
    raise FileNotFoundError(f"Training has not finished: no checkpoint_final in {folder}")


@contextmanager
def trained_session(folder: Path, fold: int = 0) -> Iterator[tuple[Callable, dict]]:
    """Our own trained model. Yields the segmenting function and the model's identity."""
    checkpoint = _final_checkpoint(folder, fold)
    with checkpoint.open("rb") as stream:
        revision = hashlib.file_digest(stream, "sha256").hexdigest()[:16]
    identity = {"model": f"{folder.name}/fold_{fold}", "revision": revision}
    yield load_predictor(folder, fold, checkpoint.name, identity), identity


def load_predictor(
    folder: Path, fold: int, checkpoint: str, identity: dict, device: str = "cuda"
) -> Callable[[Path, Path], dict]:
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    # Test-time mirroring stays off: it is several times slower, and every run must match.
    predictor = nnUNetPredictor(
        use_mirroring=False,
        device=torch.device(device),
        perform_everything_on_device=device == "cuda",
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(folder), use_folds=(fold,), checkpoint_name=checkpoint
    )
    reader = predictor.plans_manager.image_reader_writer_class()

    def run(image_path: Path, mask_path: Path) -> dict:
        image, properties = reader.read_images([str(image_path)])
        output = str(mask_path).removesuffix(".nii.gz")
        predictor.predict_single_npy_array(image, properties, None, output, False)
        return identity

    return run
