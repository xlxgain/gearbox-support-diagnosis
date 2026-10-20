# V7_04F_failure_anatomy_cdm_evidence_pack

## 做什么

本步骤不重跑模型、不重算底层实验。它读取 04B–04E 的当前 V7 输出，整理 Failure Anatomy / CDM 论文证据包。

## 输入

```text
04B = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04B_mcc5_error_concentration_negative_controls
04C = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy
04D2 = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D2_mcc5_thin_support_refinement_audit
04E = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04E_mcc5_limited_feature_residual_thickness_boundary_audit
external_05D = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\external_support\main\results\V7_05D_external_paper_ready_summary_pack
```

## 输出

```text
01_module_status_summary.csv
02_failure_anatomy_core_claims.csv
03_mcc5_paper_summary_table.csv
04_cdm_three_layer_diagnosis_table.csv
05_cross_dataset_boundary_table.csv
06_failure_anatomy_cdm_claim_gate.csv
07_key_claims.md
fig_FA1_cdm_boundary_counts.png
fig_FA2_evidence_chain.png
```

## Claim gate

| claim                                                                 | status   | evidence                                                                                                                                                                                                                                                                                                                         | caveat                                                                       |
|:----------------------------------------------------------------------|:---------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|
| Failure Anatomy / CDM evidence pack has all required upstream modules | PASS     | module_status=[{'module': '04B_error_concentration_negative_controls', 'overall_status': 'PASS'}, {'module': '04C_multirun_probability_anatomy', 'overall_status': 'PASS'}, {'module': '04D2_thin_support_refinement', 'overall_status': 'PASS'}, {'module': '04E_limited_feature_residual_boundary', 'overall_status': 'PASS'}] | 04D1 is intentionally absorbed through 04D2/04E boundary refinement.         |
| Paper-ready core claims are available                                 | PASS     | n_core_claims=6; n_PASS=6                                                                                                                                                                                                                                                                                                        | Use caveats in the table; do not overclaim causality.                        |
| MCC5 CDM boundary is support-thickness-first                          | PASS     | boundary_counts={'support_thickness_deficit_dominant': 6, 'limited_representation_gap_in_covered_residual': 3}                                                                                                                                                                                                                   | Limited covered residual subset can be discussed as secondary, not dominant. |
| Three-layer CDM action vocabulary is ready                            | PASS     | 补齐/补广, 补厚, 补强 are mapped to measurable evidence signatures and representative cases.                                                                                                                                                                                                                                             | Frame as audit-guided intervention direction, not a guarantee of accuracy.   |
| Cross-dataset boundary contrast is ready                              | PASS     | n_dataset_roles=3                                                                                                                                                                                                                                                                                                                | Do not collapse datasets into one averaged external score.                   |
