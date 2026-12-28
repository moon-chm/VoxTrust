# VoxTrust: build plan (2026-12-28)

## Recommendation
Start with cardiac MRI on M&Ms (heart: left ventricle, myocardium, right ventricle). It has expert labels and real scanners from four makers, so scanner effects can be measured, not only simulated.

Cost: slices are far apart (the reference model resamples to 8.8 mm through-plane, 1.25 mm in-plane), so the 3D heart will look stepped. If a smooth 3D model matters more than the scanner question, use BraTS brain tumour instead.

## Two traps
1. **Data leakage.** The ready-made [nnU-Net M&Ms model](https://huggingface.co/MIC-DKFZ/nnUNet_mnms) was trained on all 341 studies, including the challenge test set. Use it for the demo only. Any accuracy or robustness number from it on M&Ms is inflated. Train your own with held-out data.
2. **False confidence.** Uncertainty can miss errors. Test it before showing it as a reliability signal.

## Data
| Use | Dataset | Terms |
|---|---|---|
| Train, test, scanner shift | [M&Ms](https://www.ub.edu/mnms/) | Research use only; non-academic use needs organizer approval (as stated on the model card; read the agreement itself) |
| Check simulated motion against real | [MR-ART](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9576686/) | Brain, not heart; deliberate motion; check terms on OpenNeuro |

The ready-made model weights are CC-BY-NC-4.0 (non-commercial).

MR-ART has no role in the cardiac numbers. It only tests whether your motion simulation method behaves like real motion, and that result may not carry over to the heart.

## Split
- Train and validate on two vendors. Hold the other two out completely.
- Keep a same-vendor test set too, so vendor shift can be separated from ordinary error.
- Split by patient, never by slice or by cardiac frame.
- Fix the test sets before the first training run. Tune nothing on them.
- Check per-vendor case counts in the dataset's information file first.

## Pipeline
1. Load NIfTI, keep spacing and orientation.
2. Degrade (test data only), 5 severity levels, fixed random seeds.
3. Segment with 5 models.
4. Metrics against labels.
5. Uncertainty maps.
6. Mesh and viewer.
7. Store one results row per case, degradation, level and model.
8. Assistant reads that table.

## Making it realistic
- Noise: Rician, not plain Gaussian.
- Motion and ghosting: apply in k-space. A [magnitude-based simulation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11020361/) (brain) matched real motion better after modification.
- Cardiac specific: add slice misalignment (breath-hold shift between slices).
- Resolution: increase slice thickness and in-plane spacing.
- Calibrate severity levels against what real scans look like; have someone with radiology knowledge review samples.
- Raw scanner k-space is not available here, so call these approximations.

## Making it accurate
- Baseline: nnU-Net. [nnU-Net Revisited](https://arxiv.org/pdf/2404.09556) found CNN U-Nets in this framework still state of the art. Do not design a new network.
- Reference point: the ready-made model reports cross-validation Dice 0.899. Yours is trained on less data and a different split, so do not compare directly.
- Then test degradation augmentation and report before and after.
- Report Dice, a boundary metric (HD95 or NSD) and volume error, per structure and per vendor, with bootstrap confidence intervals. Name the metric library and version; HD95 differs between tools.

## Making it reliable
- Uncertainty: ensemble of 5 models; score each case by pairwise Dice between members. [Zenk et al. 2025](https://inrepo02.dkfz.de/record/294922/files/1-s2.0-S1361841524003177-main.pdf) supports this for failure detection.
- Compare with MC dropout and test-time augmentation.
- Judge it by risk-coverage curves: if the least certain cases are removed, does error drop?
- Show where all models agree and are still wrong. This is the tool's stated limit.
- Software tests: mesh volume of a known sphere, image and mask alignment after every transform, identical output from identical seed.
- Assistant: numbers come from code, each answer cites run IDs, and it says "not measured" when there is no row. Test it with a fixed question set.

## Real-life unknowns
Principle: never guess silently. Every case ends as **accept**, **review** or **refuse**, with a reason.

### Gate 1: input checks (before the model)
| Unknown | Action |
|---|---|
| Spacing or orientation missing, or slice positions disagree | Refuse. Never fill defaults such as 1 x 1 x 1 mm |
| NaN or infinite voxels, empty or truncated volume, missing slices | Refuse |
| Wrong modality, body part or sequence | Refuse |
| Spacing, size or intensity pattern outside the training range | Review |
| Scanner or vendor not recorded | Run, label "scanner unknown", report no vendor-specific performance |

[Silent geometry errors](https://github.com/itercharles/ContourLab/pull/172) are a documented failure: defaults replaced missing DICOM tags with no warning. This matters when you accept DICOM; NIfTI files can carry wrong headers too.

### Gate 2: unfamiliar image
Compare the model's internal features with those of the training data (Mahalanobis or nearest-neighbour distance). [Reducing feature dimensions helped](https://arxiv.org/pdf/2408.02761) in a liver segmentation study; test it on heart data.

### Gate 3: implausible result
Rules on the mask, each a reason to review:
- a structure is missing on a middle slice, or split into pieces
- myocardium does not enclose the left ventricle blood pool
- area jumps sharply between neighbouring slices
- blood pool volume at end-systole exceeds end-diastole (can also mean swapped frames)

Disease can break anatomical rules, so these flag a case and never auto-correct it.

### Gate 4: estimated quality without labels
- Ensemble disagreement (main signal).
- Optional second opinion: [reverse classification accuracy](https://arxiv.org/pdf/1901.09351), which predicted segmentation quality on UK Biobank cardiac MRI without labels for the new case.

### Ranges instead of single numbers
Report volume with an interval, using conformal prediction on a separate calibration set. The [coverage guarantee can fail under shift](https://arxiv.org/pdf/2506.18162), so state which scanners it was calibrated on and show "no guarantee" for others.

### Rules
- Data: train / validation / calibration / test. Gate thresholds are set on calibration, never on test.
- No automatic learning from new scans at first. A model that changes itself is no longer the one you tested.
- Every result stores model version, input checks and gate reasons.
- "Accept" means no check fired. It does not mean correct.

### Prove the gates work
- Feed broken inputs on purpose: missing spacing, flipped orientation, brain scan, dropped slices, pure noise.
- Report: failures caught, failures missed, good cases wrongly flagged.
- Report error on accepted cases and the share accepted, together.
- A left-right flip may pass every check. Record what gets through.

### What this still cannot show
Performance in real clinical use. That needs scans from a site outside M&Ms, review by a cardiac imaging expert, and ethics approval for any patient data.

## This machine
RTX 5050 Laptop (8 GB), 24 GB RAM, 204 GB free on E:, Python 3.10, PyTorch with CUDA working.

- Inference, viewer and degradation sweeps: feasible.
- Training: use the standard nnU-Net plan sized for about 8 GB, or the 2D configuration. Larger ResEnc presets are unlikely to fit.
- Five models is the slow part. Time a few epochs before committing; a rented GPU is the fallback.
- Your PyTorch is a development build. Make a separate environment with a stable release.

## Phases
| Phase | Deliverable | Done when |
|---|---|---|
| 1 | Data access, loader with input checks (gate 1), one case shown in 3D with the ready-made model | Mask aligns with image; broken inputs are refused |
| 2 | Metrics and degradation engine | Tests pass; Dice falls sensibly with severity |
| 3 | Own baseline, vendor split | Held-out results with intervals |
| 4 | Ensemble, uncertainty evaluation, gates 2-4, intervals | Risk-coverage curves per degradation; missed failures reported |
| 5 | Web viewer: prediction, truth, error, uncertainty | Any stored run can be opened |
| 6 | Assistant | Passes the question set |

Phases 1-4 are the research. 5-6 are presentation.

## Not verified
Full M&Ms agreement and access steps; MR-ART terms; per-vendor counts; training time on this GPU. Most sources were read as search summaries, not in full.
