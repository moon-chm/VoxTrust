# VoxTrust data

Every dataset and data file the project uses or produces. Figures were counted from the files on
28 December 2026.

## 1. M&Ms cardiac MRI (the only real medical data)

Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Segmentation Challenge. Short-axis cine MRI of
the heart with expert outlines.

| Item | Value |
|---|---|
| Location | `data/OpenDataset/` (about 15 GB, not in version control) |
| Terms | Research use only. Ask the organisers before any other use. Do not redistribute |
| Source | Requested through https://www.ub.edu/mnms/ |
| Information file | `211230_M&Ms_Dataset_information_diagnosis_opendataset.csv`, 345 rows |
| Image files | `<code>_sa.nii.gz`, 4D (rows, columns, slices, heartbeat frames) |
| Outline files | `<code>_sa_gt.nii.gz`, 345 files |
| Original folders | Training/Labeled 150, Training/Unlabeled 25, Validation 34, Testing 136 |

Outline labels: `1` left ventricle blood pool, `2` left ventricle muscle (myocardium), `3` right
ventricle. Two frames per patient are outlined: ED (relaxed, full) and ES (squeezed).

### Columns of the information file

| Column | Meaning |
|---|---|
| External code | Anonymised patient code |
| VendorName, Vendor | Scanner maker and its letter |
| Centre | Hospital number, 1 to 5 |
| ED, ES | Frame numbers of the two outlined phases |
| Age, Sex | Patient details |
| Height, Weight | Height is filled in for only 135 patients, weight for 343 |
| Pathology | Diagnosis group |

### Scanner makers and centres

| Letter | Maker | Centre | Patients |
|---|---|---|---|
| A | Siemens | 1 | 95 |
| B | Philips | 2 and 3 | 74 and 51 |
| C | GE | 4 | 75 |
| D | Canon | 5 | 50 |

Maker and centre change together, so their effects cannot be separated in any result.

### Diagnosis groups (all 345 patients)

| Code | Meaning | Patients |
|---|---|---|
| DCM | Dilated cardiomyopathy | 97 |
| NOR | Normal | 89 |
| HCM | Hypertrophic cardiomyopathy | 85 |
| Other | Other | 25 |
| HHD | Hypertensive heart disease | 24 |
| ARV | Abnormal right ventricle | 15 |
| IHD | Ischaemic heart disease | 5 |
| AHS | Athlete's heart | 3 |
| LVNC | Left ventricular non-compaction | 2 |

### Patients and images

| Measure | Minimum | Median | Maximum |
|---|---|---|---|
| Age, years | 15 | 54 | 90 |
| Weight, kg | 45 | 75 | 133 |
| In-plane voxel size, mm | 0.68 | 1.25 | 1.82 |
| Slice spacing, mm | 5.0 | 10.0 | 10.0 |
| Larger in-plane side, voxels | 220 | 256 | 548 |
| Heartbeat frames | 18 | 25 | 36 |

Sex: 211 male, 134 female.

### Problems found and how they are handled

| Problem | Handling |
|---|---|
| Outline files store labels such as 1.00000002 | Rounded, within a tolerance of 0.001 |
| 25 rows list ED and ES as 0, 0 | Frames taken from the outline file; ED has more blood pool |
| Files record no spatial unit | Treated as millimetres for this dataset (`--units mm`; the benchmark does it) |
| `A7G0P5` and `K3R0Y7` are the same scan with different maker and outline | Both excluded |
| `E9L4N2` is a copy of `C5Q2Y5` | `E9L4N2` excluded |
| `Q0Q1Y4` is a copy of `A8C9H8` | `Q0Q1Y4` excluded |

341 patients remain.

## 2. Our split

File: `data/split.csv` (columns: patient, vendor, split). Fixed once. **Do not recreate it.**
It is our own split, so results cannot be compared with the challenge leaderboard.

| Set | Patients | A | B | C | D | Used for |
|---|---|---|---|---|---|---|
| train | 131 | 57 | 74 | | | Training the models; describing usual scans |
| validation | 22 | 10 | 12 | | | Checking training; cut-off of the unfamiliar-image check |
| calibration | 22 | 10 | 12 | | | Choosing the trust threshold |
| test_same_vendor | 44 | 18 | 26 | | | Final results, scanner makers seen in training |
| test_other_vendor | 122 | | | 72 | 50 | Final results, scanner makers never seen |

| Diagnosis | train | validation | calibration | same maker test | other maker test |
|---|---|---|---|---|---|
| DCM | 53 | 5 | 12 | 18 | 9 |
| HCM | 36 | 8 | 3 | 14 | 22 |
| NOR | 33 | 7 | 5 | 9 | 33 |
| ARV | 6 | 2 | 2 | 2 | 3 |
| HHD | 3 | | | 1 | 20 |
| Other | | | | | 25 |
| IHD | | | | | 5 |
| AHS | | | | | 3 |
| LVNC | | | | | 2 |

The unseen-maker test also contains diagnoses the models never saw in training (Other, IHD, AHS,
LVNC). A drop there may come from the disease as well as the scanner.

## 3. Prepared training data

| Path | Content |
|---|---|
| `data/nnunet/raw/Dataset501_VoxTrust/` | ED and ES volumes: 262 for training, 44 for validation |
| `data/nnunet/preprocessed/Dataset501_VoxTrust/` | Resampled and normalised copies, plan, five identical folds |

No calibration or test patient is in these folders. Created by `voxtrust.prepare`.

## 4. Data the project produces

| Path | Content |
|---|---|
| `models/nnunet/` | Trained models and training logs |
| `outputs/<case>/` | `image.nii.gz`, `mask.nii.gz`, meshes (`.obj`), `report.json`, and `disagreement.nii.gz` for five models |
| `outputs/results.sqlite` | One row per patient, frame, damage, level, structure and model |
| `outputs/summary.csv` | Averages with 95% intervals |
| `outputs/uncertainty.csv` | Whether disagreement finds bad outlines |
| `outputs/thresholds.json` | Trust threshold per structure |
| `outputs/familiar.json` | Description of usual scans, made from train and validation |

### Columns of `results.sqlite`

`source`, `source_sha256`, `frame`, `truth_sha256`, `degradation`, `level`, `seed`, `model`,
`revision`, `structure`, `dice`, `hd95_mm`, `nsd`, `volume_ml`, `truth_ml`, `volume_error_ml`,
`note`, `gate_status`, `flags`, `metric_library`, `voxtrust_version`, `agreement`.

It holds patient codes, so treat it like the dataset. A value that could not be computed is empty,
never zero.

## 5. Made-up data (not results)

| Path | Made by | Purpose |
|---|---|---|
| `outputs/demo-synthetic-not-a-heart/` | Drawn circles, run through the public demo model | Viewer demo |
| `outputs/sample-disagreement-not-a-heart/` | `scripts/make_sample_case.py` | Shows the disagreement map |
| `outputs/sample/` | `scripts/make_sample_results.py` | Shows the Results and Ask pages |

The pages label sample data.

## 6. What leaves the computer

Only the `ask` command and the Ask page send anything out: your question and summary numbers, to
Groq. Images, patient codes and file names are not sent. The API key is read from `.env`.
