# Source-code map

All released files are retained because they are part of the reported DFRKG-UTA workflow or its experimental verification.  Files used only to assemble manuscript documents, cache external models, or support superseded exploratory drafts are excluded.

| Stage | Scripts | Purpose |
| --- | --- | --- |
| Configuration and preprocessing | `00_frkg_config.py`, `00_斩波器CSV预处理.py`, `01_按类别生成Batch.py` | Defines the benchmark, creates 4×1024 windows, and creates source CoT batches. |
| Teacher CoT and structured knowledge | `02_按通道生成斩波器数据的Prompt.py`, `02A_由Codex生成推理链.py`, `03_合并GPT推理链.py`, `04_抽取FRKG结构化知识.py`, `71_build_quantitative_cot_nodes.py` | Creates/masks teacher records and extracts structured vibration–manifestation–failure knowledge. |
| Graph construction | `05_构建SourceOnly_FRKG.py` | Builds weighted source-only DFRKGs from structured records. |
| Student model | `06_frkg_reasoning_core.py`, `07_train_frkg_reasoning_dg.py`, `08_infer_frkg_reasoning_dg.py` | Implements the CNN–LoRA Student, dynamic retrieval, hierarchical reasoning, training, and inference. |
| MCRA | `76_train_masked_target_mixstyle.py`, `79_masked_target_robust_prototype.py`, `80_train_masked_prototype_selftrain.py`, `84_train_masked_think_teacher.py` | Implements the three masked-target adaptation stages. |
| Comparison baselines | `18_dg_experiment_common.py`, `19_compare_ERM.py`–`24_compare_CIS2N_style.py` | Implements ERM, Deep CORAL, DANN-DG, MixStyle, DFDN-style, and CIS2N-style comparisons. |
| Repeated experiments and ablations | `40_final_ablation_common.py`, `90_run_clean_20seed_comparison.py`, `92_run_10seed_screenshot_ablation.py`, `97_run_cot_budget_study.py`, `114_run_random_frkg_semantic_intervention.py` | Runs repeated comparison, component-wise ablation, CoT-budget, and topology-faithfulness studies. |
| Visualization and result export | `91_plot_10seed_boxplots.py`, `93_plot_10seed_ablation_radar.py`, `95_plot_best_kgplus_confusion_matrices.py`, `96_plot_selected8_best_tsne.py`, `98_export_r1_codex_teacher_cot.py`, `99_export_r3_student_teacher_cot_pairs.py`, `100_plot_r2_cot_budget.py`, `102_plot_r1_cot_flowchart.py`, `106_plot_r3_teacher_student_cot_alignment.py`, `111_run_llm_model_size_comparison.py`, `112_plot_llm_model_size_comparison.py`, `115_plot_frkg_semantic_faithfulness.py`, `116_plot_single_case_dynamic_frkg.py`, `120_plot_representative_multichannel_signals.py` | Produces the figures and qualitative analyses used in the manuscript. |

The numbered filenames are retained to preserve the historical execution order and the imports used by the original scripts.
