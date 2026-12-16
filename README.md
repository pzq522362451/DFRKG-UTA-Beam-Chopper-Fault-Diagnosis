# DFRKG-UTA: Cross-Condition Fault Diagnosis of Beam Choppers

Official implementation for **Dynamic Fault Reasoning Knowledge Graph Enabled Unlabeled Target Adaptation for Cross-Condition Fault Diagnosis of Beam Choppers**.

DFRKG-UTA learns a lightweight diagnostic Student from labeled source-domain vibration signals and adapts it to an unlabeled target operating condition.  It combines a source-domain fault reasoning knowledge graph, sample-specific dynamic retrieval, and masked-target confidence-guided reasoning adaptation (MCRA).  The deployed Student does not require online large-language-model calls.

![DFRKG-UTA framework](results/figures/framework.png)

## Highlights

- **Dynamic fault reasoning knowledge graph:** Source-domain CoT records are structured as vibration nodes → manifestation nodes → failure nodes.
- **Sample-specific retrieval:** Local signal tokens retrieve top-*k* vibration nodes and activate a local reasoning subgraph.
- **MCRA adaptation:** Masked-Target Pair MixStyle, confidence-guided class-balanced pseudo-labeling, prototype self-training, and an EMA Think Teacher use only unlabeled target signals.
- **Traceable output:** The model returns a diagnostic prediction and a graph-consistent vibration–manifestation–failure path.
- **Lightweight deployment:** The Student integrates channel-gated CNN encoding, LoRA temporal modeling, hierarchical node prediction, and fault classification.

## Benchmark setting

| Item | Setting |
| --- | --- |
| Vibration input | Four channels × 1024 samples, sampled at 20 kHz |
| Operating conditions | S1: 200 r/min; S2: 400 r/min; S3: 600 r/min |
| Fault classes | A, B-4, D-4, E-3, F, J-5, K-1, and L-2 |
| Tasks | S1+S2→S3, S1+S3→S2, and S2+S3→S1 |
| Target-domain protocol | Target vibration signals are unlabeled during adaptation; target labels are used only for final evaluation |

The eight classes respectively denote the healthy state, outer-race single pitting, outer-race spalling, outer-race cracking, rolling-element multi-pitting, rolling-element single pitting, rolling-element spalling, and cage fracture.  Full definitions are provided in [`docs/experiment_protocol.md`](docs/experiment_protocol.md).

## Released materials

This repository deliberately contains only the materials required to understand and reproduce the workflow.

- All code used for preprocessing, source CoT preparation, structured knowledge extraction, graph construction, Student/MCRA training, baseline comparison, ablation, and paper-figure generation is in [`src/`](src).
- [`data/demo/`](data/demo) contains a compact processed demonstration subset (two train and two test windows per class and operating condition).  It is suitable for checking the data format; it is **not** the full experimental dataset and cannot reproduce the reported statistics.
- [`artifacts/demo_graph/`](artifacts/demo_graph) provides representative structured CoT records and the source graph for S1+S2→S3.
- [`results/figures/`](results/figures) contains selected framework and result illustrations.

Raw acquisition files, the full processed dataset, model checkpoints, intermediate runs, and external-model caches are intentionally excluded.  Please contact the corresponding author for access to the full data where appropriate.

## Repository layout

```text
DFRKG-UTA-Beam-Chopper-Fault-Diagnosis/
├── data/
│   ├── demo/                 # Small released processed subset
│   ├── raw/                  # Place full raw CSV files here (not released)
│   └── processed/            # Generated full train/test windows (not released)
├── artifacts/
│   ├── demo_graph/           # Representative structured CoT and graph files
│   ├── llm_batches/          # Generated source-domain teacher-CoT batches
│   ├── structured/           # Extracted source-domain V-M-F records
│   └── graphs/               # Constructed DFRKGs
├── runs/                     # Checkpoints, logs, and inference outputs (ignored by Git)
├── results/figures/          # Selected illustrations
├── src/                      # Reproducibility code
├── tools/                    # Packaging utilities
├── docs/                     # Protocol and source-code map
├── requirements.txt
└── README.md
```

## Installation

```bash
conda create -n dfrkg-uta python=3.10 -y
conda activate dfrkg-uta
pip install -r requirements.txt
```

The experiments were run with Python 3.10 and PyTorch 2.x.  A CUDA-capable GPU is recommended for the full benchmark.  If the optional teacher-model-scale comparison is required, install the `transformers` dependency listed in `requirements.txt` and supply the relevant local model paths.

## Data format and a quick check

The demo file contains four arrays: `x` (`N×4×1024`), integer label `y`, operating condition, and split.  It can be inspected without the full data release:

```bash
python -c "import numpy as np; d=np.load('data/demo/beam_chopper_demo.npz'); print(d['x'].shape, np.unique(d['y']))"
```

For a full reproduction, place raw CSV files under `data/raw/` following the paths defined in [`src/00_frkg_config.py`](src/00_frkg_config.py), or place the already windowed files under `data/processed/` using the same layout.  The preprocessing script uses non-overlapping 1024-point windows and separates captures 1–4 for training from capture 5 for test data.

## Reproduction workflow

The full protocol and executable command sequence are in [`docs/experiment_protocol.md`](docs/experiment_protocol.md).  In brief:

1. Preprocess raw four-channel CSV recordings into source/target windows.
2. Build source-domain batches and create source teacher CoT records; direct diagnostic answers are masked before structured extraction.
3. Extract vibration–manifestation–failure records and construct a source-only DFRKG.
4. Train the source Student with classification and hierarchical reasoning supervision.
5. Adapt to the unlabeled target condition with the three MCRA stages: Pair MixStyle, prototype self-training, and the EMA Think Teacher.
6. Evaluate once on the held-out target test set and generate diagnostic paths, baselines, ablations, and figures.

## Reported results

Across the three unseen-condition tasks, DFRKG-UTA achieved an average Accuracy of **93.38% ± 7.12%** and Macro-F1 of **93.00% ± 7.82%**.  The accompanying scripts reproduce the training/evaluation protocol; numerical results may vary with hardware and random seeds.

| Target condition | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| S1 | 93.46% ± 2.42% | 93.51% ± 2.40% |
| S2 | 99.29% ± 0.50% | 99.29% ± 0.50% |
| S3 | 87.39% ± 8.66% | 86.19% ± 9.54% |
| Average | 93.38% ± 7.12% | 93.00% ± 7.82% |

![Example result](results/figures/dynamic_reasoning_example.png)

## Code map

See [`docs/code_map.md`](docs/code_map.md) for a concise mapping from every released script to the corresponding stage of the paper.  Historical scripts for unrelated drafts, document assembly, cached model artifacts, and redundant intermediate runs are excluded.

## Citation

If you use this repository, please cite the associated paper.  Citation metadata will be added after the manuscript is accepted.

## License

No open-source license has been selected yet.  Before public release, choose a license that matches the intended reuse policy.
