# VoxTrust: tech stack and resources (checked 2026-12-28)

## Blocker to fix first
You have Python 3.10. The current [nnU-Net 2.9.2](https://pypi.org/pypi/nnunetv2/json) needs Python 3.11 or newer, and so does PyTorch 2.16. Install Python 3.12 alongside and make a new virtual environment.

## Must have
| Layer | Tool | Version / license | Job |
|---|---|---|---|
| Language | Python | 3.12 | Backend and ML |
| Deep learning | [PyTorch](https://pypi.org/pypi/torch/json), CUDA build | Current stable that nnU-Net accepts (2.9 is excluded) | Training, inference |
| Segmentation | [nnU-Net v2](https://pypi.org/pypi/nnunetv2/json) | 2.9.2, Apache-2.0 | Baseline and ensemble |
| Image I/O | SimpleITK, nibabel | SimpleITK 2.6.0, Apache-2.0 | NIfTI, geometry checks |
| Degradations | [TorchIO](https://pypi.org/pypi/torchio/json) + own Rician and slice-shift code | 1.2.1, Apache-2.0 | Robustness tests |
| Numerics | NumPy, SciPy, pandas, scikit-image | | Metrics, marching cubes |
| Metrics | [MONAI](https://pypi.org/pypi/monai/json) | 1.6.2, Apache-2.0 | Dice, HD95, NSD |
| API | FastAPI | | Serves results |
| Storage | SQLite + files on disk | | One row per case, degradation, level, model |
| Frontend | React, TypeScript, Vite | Node already installed | UI |
| 3D viewer | [NiiVue](https://registry.npmjs.org/@niivue/niivue/latest) | 0.69.0, BSD-2-Clause | Slices, volume, mesh, overlays |
| Tests, versions | pytest, git, pinned requirements file | | Reproducibility |

## Add later
| Tool | When |
|---|---|
| pydicom | When you accept DICOM |
| MLflow or Weights & Biases | When runs become hard to track (check data terms before using a hosted one) |
| Docker (installed) | When someone else must run it |

## Not needed
Kubernetes, microservices, a vector database (results are a table, so query it), a new network architecture, fine-tuning an LLM.

## Modern AI: use or skip
| Technology | Decision | Reason |
|---|---|---|
| nnU-Net ensemble | Core | [Still a strong baseline](https://arxiv.org/pdf/2404.09556) |
| [nnInteractive](https://arxiv.org/html/2503.08373) (prompt-based 3D segmentation) | Later, optional | Lets an expert fix flagged cases; weights are non-commercial |
| MedSAM2, VISTA3D | Comparison only | No cardiac MRI evidence found |
| [nnFoundation](https://arxiv.org/html/2609.26924v1) (2026 preprint) | Watch | Reports only its own model beat nnU-Net; unreviewed |
| TotalSegmentator MRI | Skip | General anatomy; not needed with M&Ms labels |
| LLM with tool calling | Assistant | Queries the results table; does no arithmetic and sees no images |

### Assistant model
| Model | Price per million tokens (input / output) | Use |
|---|---|---|
| [Claude Sonnet 5.6](https://platform.claude.com/docs/en/models/overview) | $2 / $10 | Default |
| Claude Haiku 5.5 | from $0.10 / $0.50 | Cheap option; test it on the question set first |

Rough cost, assuming 5,000 input and 1,000 output tokens per question: about $0.02 on Sonnet, so about $20 per 1,000 questions. Send only result numbers and run IDs, never images or patient identifiers, and check the M&Ms agreement before sending anything derived from the data. Keep the model behind one function so it can be swapped.

## Resources
| Resource | Have | Need |
|---|---|---|
| GPU | RTX 5050, 8 GB | Enough for inference and small training; rented GPU if 5-model training is too slow |
| RAM | 24 GB | Workable; limit nnU-Net data workers |
| Disk | 204 GB free on E: | Probably enough; degraded volumes add up, so regenerate from seeds instead of saving |
| Data | None yet | M&Ms access; MR-ART optional |
| Money | | LLM API; GPU rental if used (prices not checked) |
| People | | A cardiac imaging expert to review samples and failures; a supervisor or ethics contact for any non-public data |
| Skills | | Python, PyTorch, basic MRI physics, statistics, React |

## Not checked
Latest versions of FastAPI, React, pydicom and MLflow; MedSAM2 and VISTA3D licenses; GPU rental prices. No install has been tried.
