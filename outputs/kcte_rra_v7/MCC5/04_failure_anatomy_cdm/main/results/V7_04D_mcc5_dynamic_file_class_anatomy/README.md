# V7_04D_mcc5_dynamic_file_class_anatomy

## 做什么

读取 V7_04C 的 dynamic file classes，进一步解剖：

```text
rescued / persistent / regressed / stable correct / mixed
```

的 label-speed-load 分布、BSM 风险、support bucket、classifier consensus 和 budget trajectory。

## 输入

```text
dir_04c = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy
```

## 输出

```text
01_dynamic_class_overview.csv
02_risk_profile_by_dynamic_class.csv
03_lsl_dynamic_concentration.csv
04_classifier_consensus_by_file.csv
05_budget_trajectory_by_file.csv
06_persistent_residual_support_audit.csv
07_regression_safety_audit.csv
08_top_dynamic_file_lists.csv
09_dynamic_file_anatomy_claim_gate.csv
10_key_claims.md
```

## Claim gate

| claim                                                                                        | status   | evidence                                                                         | caveat                                                                                      |
|:---------------------------------------------------------------------------------------------|:---------|:---------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------|
| Dynamic file classes are available for label-uniform to CBI                                  | PASS     | rescue-like rows=37; regressed-like rows=16                                      | Rows are classifier-budget-file class records, not unique physical files.                   |
| Rescue-like files are more associated with blind/thin left support than stable-correct files | PARTIAL  | blind/thin rate rescue-like=1.000; stable-correct=1.000                          | This supports risk-aligned rescue enrichment, not deterministic repair.                     |
| Persistent wrong files include covered-support residuals                                     | REVIEW   | persistent covered_ge3 rate=0.041; blind/thin rate=1.000                         | Covered persistent residuals motivate 04E feature-space support-gap audit.                  |
| Regressed-like cases are explicitly monitored and limited                                    | PASS     | mean regressed-like rate=0.0370                                                  | Even if limited, regressions should be reported separately.                                 |
| Classifier-consensus anatomy is available                                                    | PASS     | files with ≥2/3 rescue-like classifier consensus=7; persistent-like consensus=24 | Consensus file counts aggregate over budgets; use detailed table for per-budget statements. |
