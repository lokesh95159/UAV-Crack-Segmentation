# Lightweight Crack Segmentation for UAV Concrete Inspection

Cross-dataset pretraining, target adaptation and repeated-run evaluation using compact encoder–decoder networks. This repository contains the archived experimental implementation and outputs; it is not a field-validated inspection system.

![Enhanced architecture](figures/Fig2_architecture.png)

## Essential repository release

This browser-upload edition includes the full primary source code, input manifests, summary metrics for all 24 training-stage runs, six figures, and the three adapted Enhanced-model checkpoints. `run_records.zip` contains the original per-run JSON histories, validation curves and per-image metrics for both stages. Extract it into the repository root only after downloading, if detailed records are needed. All other model checkpoints, individual prediction masks and preliminary runs are excluded from this edition; retain the full archive separately. No raw datasets are redistributed.

## Experimental design

Four models (Small U-Net, Separable U-Net, DSU-S16 and Enhanced) were evaluated using seeds 17, 42 and 2026. Each pipeline used 1,200 joint-source updates followed by 300 exploratory UAV adaptation updates. The adapted stage was motivated by inspection of joint-stage test results; it is not an independent confirmatory evaluation. DSU-S16 is an independently specified design-level comparator, not an exact reproduction of DSU-Net.

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| UAV75 | 50 | 10 | 15 |
| DeepCrack | 238 | 50 | 236 |
| CrackForest | 0 | 0 | 117 |

## Archived adapted-stage F1 (mean ± sample SD, three seeds)

| Model | UAV75 | DeepCrack | CrackForest |
|---|---:|---:|---:|
| standard | 0.362 ± 0.092 | 0.011 ± 0.005 | 0.070 ± 0.026 |
| separable | 0.380 ± 0.004 | 0.050 ± 0.025 | 0.103 ± 0.026 |
| dsu_s16 | 0.602 ± 0.012 | 0.028 ± 0.013 | 0.112 ± 0.059 |
| enhanced | 0.498 ± 0.019 | 0.064 ± 0.067 | 0.126 ± 0.018 |

![Repeated-run evaluation](figures/Fig4_repeated_f1.png)

Adaptation improves UAV performance relative to joint-stage results but degrades cross-domain transfer. DSU-S16 achieves the highest adapted UAV75 F1. All seeds are retained.

## Repository layout

- `src/`: dataset acquisition, preparation, models, training, adaptation, evaluation, inference and analysis.
- `data/` and `research/`: dataset instructions, manifests and protocols.
- `results/` and `joint_stage/results/`: all-run aggregate metrics and experimental summaries; three Enhanced adapted checkpoints in `results/`.
- `figures/`: architecture and quantitative figures.
- `run_records.zip`: per-run numerical records (no prediction masks).

## Installation and reproduction

Run commands from the repository root. Python 3.11 is recommended. The recorded experiment used PyTorch 2.10.0 on Apple MPS; CPU/CUDA execution can differ numerically. Use a fresh copy for retraining, and move both archived `results/` and `joint_stage/results/` outside that copy first: existing completion markers cause training to skip finished runs. The commands below regenerate the omitted checkpoints and masks.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/acquire_data.py --destination data
python src/prepare_data.py --data-root data --output research
python src/verify_reproduction.py --reference research/reference_manifest.json --current research/dataset_manifest.json
python src/test_protocol.py research/dataset_manifest.json
python src/train.py --manifest research/dataset_manifest.json --output joint_stage/results --seeds 17,42,2026
python src/evaluate.py --manifest research/dataset_manifest.json --output joint_stage/results
python src/adapt_uav.py .
python src/evaluate.py --manifest research/dataset_manifest.json --output results --grayscale
python src/count_macs.py .
python src/make_figures.py .
```

For verification with downloaded inputs, run `python src/verify_results.py --manifest research/dataset_manifest.json --output results` (and repeat with `--output joint_stage/results` if desired). Full result verification requires regenerating the omitted masks and checkpoints.

## Inference

```bash
python src/infer.py --checkpoint results/enhanced_seed42/best.pt --image /path/to/photo.jpg --output inference
```

Outputs include a binary mask, an overlay and image-space descriptors. Physical crack width and engineering severity are not inferred. Load only trusted checkpoint files.

## Data sources and use

- [UAV75](https://github.com/ben-z-original/uav75) — Benz et al. (2019).
- [DeepCrack](https://github.com/yhlleo/DeepCrack) — Liu et al. (2019).
- [CrackForest](https://github.com/cuilimeng/CrackForest-dataset) — Shi et al. (2016).

See `data/README.md` and the original upstream notices in `research/`. Qualitative panels containing source photographs and reference labels are not distributed here; `src/make_figures.py` regenerates them locally after dataset acquisition. Individual model-generated prediction masks are omitted from this edition. Confirm any applicable upstream terms and coauthor permissions before public release. No new open-source license has been assigned to the research code or checkpoints.

## Research transparency

AI assistance (ChatGPT) was used for literature retrieval, experimental code preparation, execution orchestration, analysis, figure generation and manuscript drafting, as documented in the source research records. The authors are responsible for verification and interpretation. Historical experiment locks are retained as provenance; input manifest paths were normalized for public release, so their file hashes differ from historical manifest hashes. Input identifiers, pixel hashes, numerical outputs, checkpoints and core computational code were not changed. `SHA256SUMS.txt` records the essential release file hashes.
