# VoxTrust: research notes (2026-12-28)

## Verdict
Worth building as a research tool. The parts already exist separately; the value is in joining them and in measuring whether uncertainty actually finds errors. Do not claim the robustness benchmarking or uncertainty maps as new.

## Fix in the pitch
- Name: VoxTrust (decided). Replace MEDIVISTA AI / MEDVISTA everywhere. Revised pitch below.

> VoxTrust is a medical imaging research platform that reconstructs interactive 3D anatomical models from MRI volumes and tests how reliable they are. Changes in resolution, noise, patient movement and scanner characteristics can degrade segmentation and leave important regions wrong or unclear. VoxTrust simulates these variations under controlled conditions, measures their effect on segmentation and reconstruction accuracy against expert labels, highlights uncertain regions on the 3D model, and includes an AI assistant that explains results using the recorded evaluation data. It connects reconstruction, robustness testing, uncertainty visualization and analysis in one workflow, so researchers can see how far a model can be trusted and where its limits are. It is a research tool, not a diagnostic system.
- "2D scans to 3D": reconstruct from MRI volumes (stacks of slices). One 2D image cannot give a trustworthy 3D anatomy.
- "How much you can trust it": error can only be measured where expert labels exist. On new scans you only have uncertainty, which is a warning signal, not accuracy.
- "Scanner characteristics": simulation only approximates this. Test on real multi-vendor data too.

## Prior work
| Work | Covers | Missing |
|---|---|---|
| [ROOD-MRI](https://arxiv.org/pdf/2203.06060) | MRI corruption benchmark (noise, contrast, bias field, resolution, motion) | Interactive 3D workflow (from search summary; paper not read) |
| [Uncertainty-aware U-Net study, 2026 preprint](https://arxiv.org/html/2607.22727) | Corruptions, MC dropout, uncertainty vs error | Real data (synthetic phantom only), 2D only, no tool described |
| [3D foundation models under artifacts](https://arxiv.org/html/2608.06613) | Controlled MRI artifact study | Product workflow (search summary) |
| [BraTS-GoAT ensemble robustness](https://arxiv.org/pdf/2608.13223) | Ensemble uncertainty under graded corruption | Product workflow (search summary) |
| [VessQC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13833249) | Uncertainty-guided 3D correction (napari) | Corruption testing (search summary) |
| [3D Slicer](https://www.nature.com/articles/s41598-024-80206-7), [MONAI Label](https://arxiv.org/pdf/2203.12362) | Segmentation, 3D viewing | This combined workflow |

The search found no single tool doing all of it. It was not exhaustive, so say "we found none", not "first".

## The strongest research angle
**Does uncertainty still flag errors when image quality degrades?**

In the 2026 preprint (Attention U-Net, severity 3), entropy detected failures well under contrast shift (AUROC 0.99) and Gaussian noise (0.84), but badly under motion blur, defocus, low resolution and occlusion (AUROC 0.11-0.29). This is on 10 synthetic test volumes, so it is a hypothesis to test on real data, not a finding to rely on.

A highlighted "uncertain region" that stays dark where the model is wrong is worse than no highlight.

Research questions:
1. Which degradations reduce Dice and boundary accuracy most?
2. Under which does uncertainty fail to track error?
3. Do deep ensembles, MC dropout and test-time augmentation differ here?
4. Do simulated degradations predict performance drop across real scanners?

## MVP scope
One organ, one dataset, one model, then expand.

1. Data: BraTS (brain tumour) or M&Ms (cardiac, four vendors, better for the scanner question). Check the data terms of the exact release; some BraTS releases are non-commercial.
2. Model: nnU-Net or a MONAI 3D U-Net baseline.
3. Degradations: [TorchIO](https://arxiv.org/pdf/2003.04696v3) motion, ghosting, spike, bias field, noise, blur, anisotropy; 5 severity levels. Check whether its noise model suits MRI (Rician noise may need your own code).
4. Metrics: Dice, HD95, volume error; voxel calibration; error-uncertainty overlap; failure-detection AUROC.
5. Uncertainty: 5-model ensemble, compared with MC dropout and test-time augmentation.
6. 3D: marching cubes, web viewer (VTK.js or Three.js), layers for prediction, ground truth, error, uncertainty.
7. Assistant: built last. It reads only the stored results table, cites run IDs, computes numbers in code, and refuses diagnostic questions.

## Risks
- BraTS images are preprocessed (skull-stripped, co-registered), so added artifacts are not the same as artifacts from acquisition.
- Ensembles and 3D sweeps are compute-heavy. 7 degradations x 5 levels = 35 conditions per case.
- A smooth 3D mesh can look more certain than the voxels behind it.
- "Research use only" wording does not settle regulatory status if it is later used clinically.

## Next checks before claiming novelty
- Read ROOD-MRI and the 2026 papers in full; check peer-review status.
- Search Google Scholar, MICCAI/UNSURE workshop papers and the 3D Slicer extension index.
- Check the project name for conflicts.
