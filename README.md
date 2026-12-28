# VoxTrust

A research tool that tests how reliable 3D reconstructions from heart MRI are: where they fail, how
badly, and whether the failure can be noticed. **Not a diagnostic system.**

## What it does

- Outlines the left ventricle, heart muscle and right ventricle, and builds 3D meshes.
- Damages scans in eight controlled ways and measures the effect.
- Compares scanner makers seen in training with unseen ones.
- Marks inputs and outlines that need a human look.
- Shows results in a local web app, with an assistant that answers from the measured numbers.

## Status (28 December 2026)

The software is built and its tests pass. The first model is still training, so **there are no real
results yet**. See [NEXT_STEPS.md](NEXT_STEPS.md).

## Documents

| Document | Content |
|---|---|
| [NEXT_STEPS.md](NEXT_STEPS.md) | What to run after training, step by step |
| [docs/DATA.md](docs/DATA.md) | Every dataset and data file |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Model, evaluation plan, limits |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Code, commands, web server |
| [VoxTrust_research.md](VoxTrust_research.md) | Background research |
| [VoxTrust_build_plan.md](VoxTrust_build_plan.md) | Phases and rules |
| [VoxTrust_tech_stack.md](VoxTrust_tech_stack.md) | Tools and resources |

## Setup

Developed on Windows with Python 3.12, Node.js and an NVIDIA GPU with 8 GB.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\pip install nnunetv2==2.9.2 monai==1.6.2 torchio==1.2.1 SimpleITK nibabel scikit-image fastapi uvicorn httpx pytest ruff
.venv\Scripts\pip install -e . --no-deps
cd web; npm install; npm run build; cd ..
```

Exact versions: `requirements.lock.txt`.

## Use

```powershell
.venv\Scripts\voxtrust check scan.nii.gz --frame 0
.venv\Scripts\voxtrust run scan.nii.gz --frame 0 --out outputs\case01
.venv\Scripts\voxtrust serve --port 8137          # http://127.0.0.1:8137
```

Or open the app and use **Upload** to drop in a NIfTI file or a zip of short-axis cine DICOM files; it is processed with the public demo model.

PNG or JPG slices can also be uploaded for a rough preview: you type the pixel size and slice gap,
and the result is always marked for review.

Every run ends as `accept`, `review` or `refuse`. `accept` means no check fired, not that the result
is correct. Add `--units mm` only for files you know are in millimetres, such as M&Ms.

To see the pages before real results exist:

```powershell
.venv\Scripts\python scripts\make_sample_results.py
.venv\Scripts\voxtrust serve --port 8137 --db outputs/sample/results.sqlite --split outputs/sample/split.csv
```

The pages label sample data as made up.

## Data and training

Get M&Ms from its organisers and put it in `data\OpenDataset`. It is research use only.

```powershell
.venv\Scripts\voxtrust split data\OpenDataset          # audit and preview
.venv\Scripts\voxtrust split data\OpenDataset --write  # once only; never redo a split
.venv\Scripts\python -c "from pathlib import Path; from voxtrust.prepare import prepare; prepare(Path('data/OpenDataset'), Path('data/split.csv'), Path('data/nnunet'))"
$env:nnUNet_raw="$PWD\data\nnunet\raw"
$env:nnUNet_preprocessed="$PWD\data\nnunet\preprocessed"
$env:nnUNet_results="$PWD\models\nnunet"
.venv\Scripts\nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres --verify_dataset_integrity
.venv\Scripts\nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_250epochs
```

Control a background run (add `-Fold 1` to `-Fold 4` for the other models):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train.ps1 status    # or pause, resume, stop
```

## Evaluation

```powershell
.venv\Scripts\voxtrust benchmark data\OpenDataset                     # both test sets
.venv\Scripts\voxtrust report                                         # outputs\summary.csv
.venv\Scripts\voxtrust benchmark data\OpenDataset --folds 0 1 2 3 4   # five models
.venv\Scripts\voxtrust uncertainty                                    # outputs\uncertainty.csv
.venv\Scripts\voxtrust calibrate                                      # needs calibration results
.venv\Scripts\voxtrust check-threshold
.venv\Scripts\voxtrust fit-familiar                                   # unfamiliar-image check
.venv\Scripts\voxtrust evaluate scan.nii.gz --truth mask.nii.gz --frame 0   # one labelled scan
```

Do not tune anything on test results.

Unfamiliar-image check, measured on the 44 validation scans: 2 flagged as they are, 44 with inverted
brightness, 44 with heavy noise, 0 to 6 with other heavy damage. Its cut-off was set on the same
scans, so the first figure is optimistic.

## Assistant

Put `GROQ_API_KEY=<your key>` in `.env` (ignored by version control; do not share it).

```powershell
.venv\Scripts\voxtrust ask "Which degradation hurts the right ventricle most at level 3?"
```

Your question and summary numbers go to Groq. Images, patient codes and file names do not. Read the
looked-up numbers under each answer: the automatic check cannot tell whether a real number was used
for the wrong thing.

## Limits

- Research only. Heart short-axis cine MRI. NIfTI files, or zipped DICOM through Upload.
- Modality, body part and consistently written left-right flips are not checked.
- A scan that passes every check can still be outlined badly.
- Damage is simulated and not matched to real artifacts.
- The demo model was trained on all of M&Ms: never report accuracy from it (CC-BY-NC-4.0).

## Tests

```powershell
.venv\Scripts\pytest
.venv\Scripts\ruff check src tests scripts
cd web; npm test
```
