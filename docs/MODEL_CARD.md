# VoxTrust model card

## Status

On 28 December 2026 the first model is still training. **There are no test results yet.**

## Purpose

Outline three heart structures in short-axis cine MRI, so that the reliability of those outlines can
be studied. Research only. Not for diagnosis, treatment or any decision about a person.

## Model

| Item | Value |
|---|---|
| Framework | nnU-Net 2.9.2, `3d_fullres` |
| Network | Plain 3D U-Net, 7 stages, 32 to 320 channels |
| Patch size (slices, rows, columns) | 12 x 320 x 320 |
| Voxel size used (mm) | 8.0 x 1.25 x 1.25 |
| Batch size | 3 |
| Trainer | `nnUNetTrainer_250epochs` (250 rounds instead of the usual 1000) |
| Test-time mirroring | Off |
| Hardware | RTX 5050 Laptop, 8 GB |
| Time | About 2 min 55 s per round, about 12 hours per model |

## Data

131 training and 22 validation patients from Siemens and Philips scanners. See [DATA.md](DATA.md).

## Ensemble

Five folds with identical patients, differing only by random chance. The outline is the majority
vote; agreement is the average Dice between pairs of models. Only the first model is being trained;
the other four are not yet trained.

## Planned evaluation

- 166 test patients, both outlined frames.
- Clean scans and eight kinds of simulated damage at five levels (41 versions each).
- Dice, 95th percentile surface distance, surface Dice at 2 mm, volume error.
- 95% bootstrap intervals over patients, per scanner maker.

### Simulated damage, levels 1 to 5

| Damage | What changes | Level 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Noise | Rician noise, share of bright intensity | 0.02 | 0.04 | 0.07 | 0.11 | 0.16 |
| Uneven brightness | Strength of smooth shading | 0.15 | 0.3 | 0.5 | 0.7 | 0.9 |
| Blur | Gaussian width, mm | 0.6 | 1.0 | 1.5 | 2.1 | 2.8 |
| Low resolution | Share of frequencies kept | 0.75 | 0.6 | 0.45 | 0.35 | 0.25 |
| Motion | Share of lines moved | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 |
| | Shift, mm | 1.5 | 2.5 | 4 | 6 | 8 |
| | Rotation, degrees | 1 | 2 | 3 | 4 | 5 |
| Ghosting | Strength of the repeated copy | 0.08 | 0.16 | 0.28 | 0.42 | 0.6 |
| Thick slices | Blend with neighbouring slices | 0.1 | 0.18 | 0.27 | 0.37 | 0.48 |
| Shifted slices | Largest slice shift, mm | 2 | 3.5 | 5 | 7.5 | 10 |

These levels are not matched to real scanner artifacts.

## Limits

- One dataset, one organ, one kind of MRI.
- Training makers are only Siemens and Philips.
- Scanner maker and hospital cannot be separated.
- 250 rounds may be less accurate than 1000; the difference is not measured here.
- Five similar models can share the same mistake and still agree.
- The calibration set is small (22 patients), so the threshold is an estimate.
- Children are not represented (youngest patient is 15).

## Public demo model

The viewer demo uses `MIC-DKFZ/nnUNet_mnms` (CC-BY-NC-4.0). It was trained on all of M&Ms,
including its test patients. **Never report accuracy from it.**

## Credit

- V. M. Campello et al., "Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Segmentation: The
  M&Ms Challenge", IEEE Transactions on Medical Imaging, 2021.
- F. Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image
  segmentation", Nature Methods, 2021.
