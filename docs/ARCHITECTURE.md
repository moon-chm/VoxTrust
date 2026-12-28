# VoxTrust architecture

## Flow for one scan

```
scan (.nii/.nii.gz)
  -> input checks            refuse stops here
  -> unfamiliar-image check
  -> model, or five models   outline and disagreement map
  -> anatomy rules
  -> agreement threshold     five models only
  -> meshes and report.json  accept or review
```

`accept` means no check fired. It does not mean the outline is correct.

## Checks

| Gate | Module | Flags |
|---|---|---|
| 1. Input | `loader.py` | Format, spacing, orientation, units, size, blank slices, bad values |
| 2. Unfamiliar image | `familiar.py` | Image statistics far from the training scans |
| 3. Anatomy | `plausibility.py` | Missing structure, gaps, split pieces, sharp area change, open muscle ring |
| 4. Agreement | `threshold.py`, `pipeline.py` | Models disagree more than the chosen limit |

## Code

| File | Role |
|---|---|
| `cli.py` | Commands |
| `report.py` | Accept, review, refuse |
| `loader.py` | Load and check a scan |
| `dicom.py` | Zipped DICOM to NIfTI, without patient fields |
| `pictures.py` | PNG or JPG slices with typed sizes, preview only |
| `reconstruct.py` | Labels, volumes, meshes |
| `segment.py` | Demo model and our trained models |
| `ensemble.py`, `uncertainty.py` | Majority vote, disagreement, error detection scores |
| `pipeline.py` | One scan from start to report |
| `degrade.py`, `metrics.py`, `evaluate.py` | Simulated damage and scoring |
| `dataset.py`, `split.py`, `prepare.py` | Audit, patient split, training data |
| `benchmark.py`, `analysis.py`, `results.py` | Whole test sets and summaries |
| `evidence.py`, `assistant.py` | Fixed queries over results, and the Groq assistant |
| `server.py`, `uploads.py` | Local web server, browser upload |
| `web/src/` | Start page, Upload, Viewer, Results, Ask |
| `scripts/` | Training control and made-up sample data |
| `voxtrust-logo-kit/` | Brand files |

## Commands

| Command | Does |
|---|---|
| `check` | Input checks only |
| `run` | Full flow for one scan |
| `serve` | The web app |
| `evaluate` | One labelled scan under all damage |
| `split` | Audit the dataset and fix the split |
| `benchmark` | Whole patient sets |
| `report` | Summary table |
| `uncertainty` | Whether disagreement finds errors |
| `calibrate`, `check-threshold` | Choose and try the trust threshold |
| `fit-familiar` | Learn what usual scans look like |
| `ask` | Question the results |

Run `voxtrust <command> --help` for options.

## Web server

Listens on 127.0.0.1 only and rejects other host names.

| Route | Returns |
|---|---|
| `GET /api/cases` | Stored runs and their status |
| `GET /api/cases/{id}` | One report |
| `GET /api/cases/{id}/files/{name}` | Image, outline, disagreement or mesh, from a fixed list |
| `POST /api/uploads` | Stores a scan (up to 500 MB) and returns its size |
| `POST /api/uploads/{id}/run` | Runs the scan with the demo model, then deletes the upload |
| `POST /api/pictures` | Stacks 4 to 40 pictures with typed pixel size and slice gap |
| `DELETE /api/uploads/{id}` | Discards an upload |
| `GET /api/results` | Data for the Results page |
| `POST /api/ask` | Assistant answer; JSON only, question up to 500 characters |

## Assistant

The model (`openai/gpt-oss-120b` on Groq) can only call four queries: `describe`, `metric`,
`change_from_clean`, `rank_degradations`. Code does the arithmetic. Each result has a run ID, and
numbers or IDs that no query returned are flagged. It cannot detect a real number used for the wrong
thing.
