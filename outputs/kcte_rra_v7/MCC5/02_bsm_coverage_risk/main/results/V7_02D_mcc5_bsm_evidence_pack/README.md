# V7_02D_mcc5_bsm_evidence_pack

## 做什么

本步骤不重新训练、不重新计算 BSM。它读取 02A、02B、02C 的结果，整理成 BSM 章节可直接使用的 paper-ready 表、图和 claim gate。

## 输入

```text
02A_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02A_mcc5_bsm_error_association_from_03B
02B_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02B_mcc5_bsm_negative_controls_from_03B
02C_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02C_mcc5_bsm_orthogonal_interaction_from_02A
```

## 输出

```text
01_table_bsm_error_association_baseline.csv
02_table_bsm_error_association_by_classifier.csv
03_table_support_bucket_gradient.csv
04_table_negative_control_delta.csv
05_table_full_and_labelspeed_rank_summary.csv
06_table_orthogonal_cv_summary.csv
07_bsm_claim_gate.csv
08_key_claims.md
fig_BSM1_support_bucket_gradient.png
fig_BSM2_negative_control_auc_delta.png
fig_BSM3_orthogonal_auc_delta.png
run_manifest.json
output_hashes.csv
```

## Claim gate

| claim                                                                                                                 | status               | evidence                                                                       | caveat                                                                                                           |
|:----------------------------------------------------------------------------------------------------------------------|:---------------------|:-------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------|
| BSM density-risk positively ranks file-level errors under baseline small-file sampling                                | PASS                 | AUC range=0.659-0.748; Spearman range=0.248-0.476                              | Claim anchored on random/label-uniform/condition-balanced baselines, not on CBI after intervention.              |
| BSM0 files have higher wrong rate than non-BSM0 files under baselines                                                 | PASS                 | BSM0 wrong-gap range=0.362-0.466                                               | BSM0 may disappear under CBI at higher budgets, so use baseline rows for this claim.                             |
| Full label-speed-load BSM is not explained by random placebo groupings                                                | PASS                 | full-minus-placebo AUC mean range=0.200-0.200; Spearman mean range=0.353-0.354 | Placebo controls are post-hoc grouping controls; they do not prove causality.                                    |
| BSM is not merely label-only class imbalance                                                                          | PASS                 | full-minus-label-only AUC=0.118; Spearman=0.215                                | Label-only BSM0 gap can be larger because unseen classes are extreme; density-risk/AUC is the cleaner evidence.  |
| Speed is the dominant MCC5 condition-fracture axis; load adds weaker incremental information                          | PASS_WITH_REFINEMENT | full-minus-label-speed AUC=0.016; Spearman=0.037                               | Do not claim full label-speed-load is universally best on every metric; label-speed is a strong partial concept. |
| BSM provides incremental wrong-risk information after controlling label, speed, load, selector, classifier and budget | PASS                 | baseline controls+BSM ΔAUC=0.090; ΔAP=0.143; Δlog-loss=-0.082                  | This is predictive/associational evidence, not causal proof.                                                     |

## 使用原则

这些表用于写 BSM 章节。Coverage-aware / CBI 章节仍使用 03B same-budget selector comparison。不要把 BSM 关联分析写成因果证明。
