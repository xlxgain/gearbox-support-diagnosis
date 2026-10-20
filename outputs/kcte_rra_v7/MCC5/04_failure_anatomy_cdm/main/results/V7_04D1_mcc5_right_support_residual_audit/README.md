# V7_04D1_mcc5_right_support_residual_audit

## 做什么

04D 主要看的是 left support。04D1 读取 04A 的 `03_val_file_support_bank.csv` 和 `07_transition_bank_primary.csv`，同时 join：

```text
left_selector support
right_selector support
```

用来判断 persistent wrong 在 CBI 后到底是：

```text
left_thin -> right_thin
left_thin -> right_covered
left_covered -> right_covered
left_covered -> right_thin
```

## 输入

```text
dir_04a = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank
dir_04c = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy
dir_04d = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D_mcc5_dynamic_file_class_anatomy
```

## 输出

```text
01_transition_left_right_support_bank.csv
02_state_support_route_summary.csv
03_persistent_wrong_right_support_audit.csv
04_rescued_right_support_audit.csv
05_regressed_right_support_audit.csv
06_file_level_support_route_summary.csv
07_dynamic_class_right_support_bank.csv
08_dynamic_class_right_support_summary.csv
09_residual_route_decision_summary.csv
10_residual_route_claim_gate.csv
11_key_claims.md
```

## Claim gate

| claim                                                                     | status   | evidence                                                                                              | caveat                                                                                       |
|:--------------------------------------------------------------------------|:---------|:------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|
| Left/right support join is complete                                       | PASS     | n_route_rows=25920; missing_right_support=0                                                           | This fixes the 04D left-support-only limitation.                                             |
| CBI changes right-side support relative to label-uniform                  | PASS     | weighted mean support delta right-left=0.0111                                                         | Support increase is a structural audit, not a performance claim.                             |
| Rescued events include explicit left-thin to right-covered support repair | PASS     | rescued left_thin→right_covered rate=0.0086; left_thin→right_thin rate=0.9705                         | A rescued file can be rescued without becoming fully covered in every repeat.                |
| Persistent wrong right-support route is quantified before 04E             | REVIEW   | persistent right_covered_ge3 weighted rate=0.0076; right_thin weighted rate=0.9924                    | If REVIEW, 04E must not overclaim feature-space residuals.                                   |
| 04E route decision is available                                           | PARTIAL  | mean persistent right_covered_ge3=0.0120; interpretations={'unresolved_coverage_deficit_dominant': 9} | This determines whether 04E should be full feature residual audit or limited residual audit. |
| Dynamic persistent class has right-support summary                        | PASS     | stable_persistent_wrong mean right_covered_ge3 rate=0.0157                                            | This is file-probability class summary; use route decision for 04E scope.                    |
