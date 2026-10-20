# V7_04A_mcc5_failure_anatomy_file_state_bank

## 做什么

本步骤不重训模型。它读取当前 V7 MCC5 的 CBI 文件级预测、selected assignments 和 raw-locked metadata，生成 Failure Anatomy / CDM 后续统一使用的 file-state bank。

## 输入

```text
03B_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel
03D_dir = 
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv
split_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv
```

## 输出

```text
01_input_manifest_simple.csv
02_selected_assignments_unified.csv
03_val_file_support_bank.csv
04_file_predictions_unified.csv
05_file_state_bank_with_bsm.csv
06_pairing_completeness_audit.csv
07_transition_bank_primary.csv
08_transition_summary_primary.csv
09_anatomy_ready_claim_gate.csv
10_key_claims.md
```

## Claim gate

| claim                                                             | status   | evidence                                                                                  | caveat                                                                                   |
|:------------------------------------------------------------------|:---------|:------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------|
| Unified file-state bank is non-empty                              | PASS     | n_file_state_rows=34560, n_unique_val_files=48                                            |                                                                                          |
| Every file-state row has BSM/support metadata                     | PASS     | missing_support_rows=0                                                                    |                                                                                          |
| Primary selector pairing is complete for random/label-uniform/CBI | PASS     | primary_present_rate=1.000; identical_val_file_set_rate=1.000                             | Failure Anatomy transitions require paired validation files.                             |
| Transition bank is available for primary comparisons              | PASS     | observed_transitions=['label_uniform_to_cbi', 'random_to_cbi', 'random_to_label_uniform'] |                                                                                          |
| 20/40/60 budget levels are available for MCC5 anatomy             | PASS     | fractions=[0.2, 0.4, 0.6]                                                                 | If REVIEW, anatomy can still proceed but budget-response interpretation must be limited. |
| Selected assignments and support bank are available               | PASS     | n_selected_rows=13840, n_support_rows=11520, selected_outside_val_check=0                 |                                                                                          |
