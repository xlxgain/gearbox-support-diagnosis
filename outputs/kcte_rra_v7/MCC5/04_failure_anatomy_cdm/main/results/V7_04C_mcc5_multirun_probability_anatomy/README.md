# V7_04C_mcc5_multirun_probability_anatomy

## 做什么

读取 V7_04A 的 file-state bank 和 transition bank，使用 20 repeats 计算文件级正确概率和动态状态概率：

```text
p_correct_random
p_correct_label_uniform
p_correct_cbi
p_rescued
p_persistent_wrong
p_regressed
p_stable_correct
```

本步骤不重训模型，不读取旧 V5/V6 实验输出。

## 输入

```text
dir_04a = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank
dir_04b = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04B_mcc5_error_concentration_negative_controls
```

## 输出

```text
01_file_correct_probability_by_selector.csv
02_selector_probability_wide.csv
03_file_transition_probability.csv
04_transition_state_probability_summary.csv
05_rescue_enrichment_by_risk_bucket.csv
06_dynamic_file_classes.csv
07_dynamic_class_summary.csv
08_label_speed_load_transition_summary.csv
09_probability_risk_association.csv
10_probability_event_regression.csv
11_probability_anatomy_claim_gate.csv
12_key_claims.md
```

## Claim gate

| claim                                                                           | status   | evidence                                                                  | caveat                                                                                                  |
|:--------------------------------------------------------------------------------|:---------|:--------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------|
| CBI changes multi-run file correctness probability over label-uniform           | PASS     | mean Δp_correct=0.0512; mean p_rescued=0.1606; mean p_regressed=0.1095    | This is a probability anatomy result, not a single-run rescued-file story.                              |
| CBI rescue probability is enriched in blind/thin left-support regions           | PASS     | mean p_rescued blind/thin=0.1696; support_ge3=0.0630                      | If PARTIAL at higher budgets, interpret as risk already repaired or residual becoming covered-but-hard. |
| Left-selector density risk is associated with dynamic transition probabilities  | PASS     | mean Spearman density~p_rescued=0.0663; density~p_persistent_wrong=0.1649 | Association can weaken after CBI repair or at larger budgets.                                           |
| Risk variables add label-controlled explanatory signal for stable rescue events | PASS     | ΔAUC=0.2488; Δlogloss_improvement=0.1111; coef_density=-0.2375            | This supports error-structure alignment; it is not a causal proof.                                      |
| Stable regressions are monitored as a safety counterweight                      | PASS     | mean stable-regressed event rate=0.0023                                   | Report regressions separately; do not hide trade-offs.                                                  |
