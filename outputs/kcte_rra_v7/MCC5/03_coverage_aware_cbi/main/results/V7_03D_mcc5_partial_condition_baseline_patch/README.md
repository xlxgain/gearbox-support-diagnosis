# V7_03D_mcc5_partial_condition_baseline_patch

## 做什么

本步骤补跑两个 Coverage-aware 侧枝 baseline：

```text
label_speed_balanced_random
label_load_balanced_random
```

目的不是替代 03B 主实验，而是回答审稿人可能的问题：

```text
CBI-LUCF 的收益是否只是 label-speed 或 label-load balancing 的结果？
```

## 输入

```text
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv
split_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv
old_03B_metric_by_run = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel\06_metric_by_run_with_bsm.csv
```

## 输出

```text
01_patch_selected_assignments.csv
02_patch_selector_support_summary_raw.csv
03_patch_bsm_by_run.csv
04_patch_bsm_summary.csv
05_patch_window_prediction_bank.csv
06_patch_metric_by_run_with_bsm.csv
07_patch_paper_metric_summary_with_bsm.csv
08_combined_metric_by_run_with_bsm.csv
09_combined_paper_metric_summary_with_bsm.csv
10_combined_cbi_vs_expanded_baselines_delta.csv
11_combined_cbi_vs_expanded_baselines_aggregate.csv
12_combined_cbi_claim_gate.csv
13_U_select_manifest.json
14_no_target_leak_audit.md
15_key_claims.md
```

## Claim gate

| claim                                                          | status   | evidence                                                                                                                                     | caveat                                                                                                                                   |
|:---------------------------------------------------------------|:---------|:---------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| CBI-LUCF remains favorable against label_speed_balanced_random | PARTIAL  | file_acc range=-0.008 to 0.074; file_macro_f1 range=-0.015 to 0.067; file_gmean range=0.010 to 0.078; density_risk_a1p0 range=0.012 to 0.042 | Partial-condition baselines test whether CBI gains are reducible to label-speed or label-load balancing.                                 |
| CBI-LUCF remains favorable against label_load_balanced_random  | PASS     | file_acc range=0.015 to 0.082; file_macro_f1 range=0.014 to 0.077; file_gmean range=0.002 to 0.135; density_risk_a1p0 range=0.029 to 0.052   | Partial-condition baselines test whether CBI gains are reducible to label-speed or label-load balancing.                                 |
| CBI-LUCF is not merely label-speed balancing                   | PARTIAL  | file_macro_f1 range=-0.015 to 0.067; density_risk_a1p0 range=0.012 to 0.042                                                                  | If diagnostic gains are partial but density-risk improves, describe label-speed as the strongest partial baseline rather than a failure. |
| CBI-LUCF holds under expanded baseline set                     | PASS     | density_risk_a1p0 range=0.012 to 0.127; bsm0_rate range=0.011 to 0.274; file_macro_f1 range=0.007 to 0.127                                   | Expanded set is stricter than primary label-uniform baseline; use baseline-specific caveats where needed.                                |
| No target leakage in 03D patch                                 | PASS     | Patch selectors draw only from train_pool/train candidates; evaluation remains val-only; previous 03B is read only for post-hoc combination. | See no_target_leak_audit.md and U_select_manifest.json.                                                                                  |
