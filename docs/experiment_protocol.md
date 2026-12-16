# Experiment protocol

## 1. Task definition

The benchmark contains three leave-one-condition-out tasks.  For each task, two operating conditions provide labeled source signals and the remaining condition provides unlabeled target signals during adaptation.

| Task | Source conditions | Unlabeled target condition | Rotation speed |
| --- | --- | --- | ---: |
| T1 | S1 + S2 | S3 | 600 r/min |
| T2 | S1 + S3 | S2 | 400 r/min |
| T3 | S2 + S3 | S1 | 200 r/min |

The eight diagnostic classes are listed below.

| Code | State / fault mode | Geometric setting |
| --- | --- | --- |
| A | Healthy bearing | No defect |
| B-4 | Outer-race single pitting | Diameter 0.8 mm; depth 0.5 mm |
| D-4 | Outer-race spalling | Width 1.2 cm; depth ≈0.5 mm |
| E-3 | Outer-race cracking | Width 1.0 mm; depth 3.0 mm |
| F | Rolling-element multi-pitting | Three pits; diameters 0.2/0.5/1.0 mm; depth 0.5 mm |
| J-5 | Rolling-element single pitting | Diameter 1.0 mm; depth 0.5 mm |
| K-1 | Rolling-element spalling | Width 1.0 mm |
| L-2 | Cage fracture | Fracture depth 5.0 mm |

## 2. Full reproduction steps

Run all commands from the repository root after placing the full data under `data/raw/`.  The commands below illustrate T1; replace the source and target conditions for T2 and T3.

### Step 1. Preprocess vibration recordings

```bash
python src/00_斩波器CSV预处理.py --repeat R01
```

The script creates non-overlapping 1024-point windows from four-channel CSV recordings.  Captures 1–4 are assigned to training and capture 5 to the held-out test set.

### Step 2. Prepare source-domain teacher CoT

```bash
python src/01_按类别生成Batch.py --condition S1 --repeat R01
python src/01_按类别生成Batch.py --condition S2 --repeat R01
python src/02A_由Codex生成推理链.py --conditions S1 S2 --repeat R01 --channel CH1
python src/03_合并GPT推理链.py --condition S1 --repeat R01 --channel CH1
python src/03_合并GPT推理链.py --condition S2 --repeat R01 --channel CH1
```

The released implementation creates auditable source-only CoT records from the statistical descriptors and the source teacher rationale mapping.  It does **not** make a hosted LLM/API call and does not contain any credentials.  It must never be executed for target samples because target labels and target CoT are excluded from adaptation.

### Step 3. Extract structured knowledge and build the graph

```bash
python src/04_抽取FRKG结构化知识.py --condition S1 --repeat R01 --split train
python src/04_抽取FRKG结构化知识.py --condition S2 --repeat R01 --split train
python src/05_构建SourceOnly_FRKG.py --source-conditions S1 S2 --target-condition S3 --run-name S1_S2_to_S3 --graph-type llm
```

This stage masks direct diagnostic answers and fault-class terms before extraction.  The resulting source-only graph contains vibration, manifestation, and failure nodes; only vibration→manifestation and manifestation→failure edges are allowed.

### Step 4. Train the source Student

```bash
python src/07_train_frkg_reasoning_dg.py ^
  --source-conditions S1 S2 --target-condition S3 ^
  --graph-name S1_S2_to_S3 --run-name SOURCE_S1_S2_to_S3 ^
  --variant dynamic_frkg --reasoning-supervision structured
```

The Student uses channel-gated multi-scale CNN features, a LoRA-enhanced Transformer, dynamic top-*k* retrieval, hierarchical reasoning, and the reasoning classification branch.

### Step 5. Run MCRA on unlabeled target signals

```bash
python src/76_train_masked_target_mixstyle.py ^
  --init-run SOURCE_S1_S2_to_S3 --run-name MCRA_MIX_S1_S2_to_S3 --target-condition S3

python src/80_train_masked_prototype_selftrain.py ^
  --init-run MCRA_MIX_S1_S2_to_S3 --run-name MCRA_PROTO_S1_S2_to_S3 --target-condition S3

python src/84_train_masked_think_teacher.py ^
  --init-run MCRA_PROTO_S1_S2_to_S3 --run-name DFRKG_UTA_S1_S2_to_S3 --target-condition S3
```

The three scripts respectively perform Masked-Target Pair MixStyle, confidence-selected class-balanced prototype self-training, and EMA Think Teacher correction.  Target labels, target CoT, and target normalization statistics are not used in these stages.

### Step 6. Evaluate once on the target test set

```bash
python src/08_infer_frkg_reasoning_dg.py --run-name DFRKG_UTA_S1_S2_to_S3 --target-condition S3 --repeat R01
```

Metrics, predicted class probabilities, hierarchical node predictions, retrieved nodes, and graph-consistent reasoning paths are written under `runs/`.

### Step 7. Run comparisons and analysis

Baseline entry points are `19_compare_ERM.py` through `24_compare_CIS2N_style.py`.  The scripts below orchestrate repeated experiments and generate the associated paper analyses:

```bash
python src/90_run_clean_20seed_comparison.py
python src/92_run_10seed_screenshot_ablation.py
python src/91_plot_10seed_boxplots.py
python src/93_plot_10seed_ablation_radar.py
python src/95_plot_best_kgplus_confusion_matrices.py
python src/96_plot_selected8_best_tsne.py
python src/97_run_cot_budget_study.py
python src/114_run_random_frkg_semantic_intervention.py
python src/115_plot_frkg_semantic_faithfulness.py
python src/116_plot_single_case_dynamic_frkg.py
```

These reproduction scripts use the run names and directory conventions generated by the preceding stages.  Inspect the command-line options (`--help`) before changing task names, seeds, or hyperparameters.

## 3. Protocol safeguards

- The source-only graph is constructed from source-domain records only.
- The target condition is excluded from CoT generation, structured-record construction, graph construction, normalization-statistic estimation, model selection, and hyperparameter selection.
- Target labels are read only by the final inference/evaluation script.
- The class-organized target file layout is used solely to enumerate signal files; training labels are discarded by the adaptation loaders.
