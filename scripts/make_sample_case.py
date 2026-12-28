"""A made-up five-model case from the circle demo, to look at the disagreement map.

The five "models" are the demo outline grown or shrunk by a voxel. Nothing here is a result.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from voxtrust.ensemble import combine
from voxtrust.pipeline import run_case

OUT = Path(__file__).resolve().parents[1] / "outputs"


def member(number: int, source: np.ndarray):
    identity = {"model": f"sample/{number}", "revision": "0"}

    def run(image_path: Path, mask_path: Path) -> dict:
        image = nib.load(image_path)
        grow = ndimage.grey_dilation if number % 2 else ndimage.grey_erosion
        mask = source if number == 0 else grow(source, size=(1 + number, 1 + number, 1))
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), image.affine), mask_path)
        return identity

    return run, identity


def main() -> None:
    demo = OUT / "demo-synthetic-not-a-heart"
    mask = np.asanyarray(nib.load(demo / "mask.nii.gz").dataobj)
    segmenter, _ = combine([member(n, mask) for n in range(5)], "sample")
    target = OUT / "sample-disagreement-not-a-heart"
    run_case(demo / "image.nii.gz", target, segmenter=segmenter, units_mm=True)
    print(f"Made-up case written to {target}")


if __name__ == "__main__":
    main()
