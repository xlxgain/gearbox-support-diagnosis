# V7_04B_mcc5_error_concentration_negative_controls

## 做什么

读取 V7_04A 的 file-state bank，不重训模型，执行 Failure Anatomy / CDM 模块中的：

```text
E02 label-uniform anchored error concentration
E03 negative-control explanatory comparison
E04 label-controlled regression
```

## 输入

```text
dir_04a = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank
```

## 输出

```text
01_risk_family_file_bank.csv
02_error_risk_long.csv
03_error_concentration_by_bucket.csv
04_error_overrepresentation_summary.csv
05_negative_control_explanatory_power.csv
06_label_controlled_logistic_regression.csv
07_regression_bootstrap_ci.csv
08_concept_error_map_full_lsl.csv
09_error_concentration_claim_gate.csv
10_key_claims.md
```

## Claim gate

| claim                                                                                     | status   | evidence                                                                     | caveat                                                                                          |
|:------------------------------------------------------------------------------------------|:---------|:-----------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|
| Blind/thin full-LSL support structure exists under label-uniform baseline                 | PASS     | mean lowcov≤1 rows=636.3; mean lowcov≤2 rows=849.7                           | This is a structure-existence check, not an accuracy claim.                                     |
| Errors are over-represented in high full-LSL BSM regions                                  | PASS     | mean OR(lowcov≤1)=3.413; mean RD(lowcov≤1)=0.229; mean RD(top-density)=0.251 | Over-representation does not mean coverage explains all errors.                                 |
| Full label-speed-load BSM is stronger than label-only / condition-only / placebo risk     | PASS     | AUC full_lsl=0.678; label_only=0.493; condition=0.561; placebo=0.505         | AUC is an explanatory association screen, not a diagnostic model claim.                         |
| Full-LSL risk retains explanatory signal after label/condition/classifier/budget controls | PASS     | ΔAUC=0.0606; Δlogloss_improvement=0.0632; coef_density=0.4829                | Controls reduce confounding by label and condition, but this remains observational association. |
| Bootstrap uncertainty for full-LSL label-controlled regression is available               | PASS     | coef_density_CI=[0.3994, 0.5914]; ΔAUC_CI=[0.0447, 0.0811]                   | Use CI as uncertainty context; do not require every interval to exclude zero for narrative use. |
