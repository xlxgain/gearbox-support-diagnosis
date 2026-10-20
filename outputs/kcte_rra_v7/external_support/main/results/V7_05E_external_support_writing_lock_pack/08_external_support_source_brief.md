# V7 External Support Writing Lock Source Brief

> Scope: Aalto and Paderborn external support consolidated from V7_05D and V7_05C.

## Status

```text
status=PASS
paper_position=Regime-aware external support; not pooled external benchmark.
n_missing_required_files=0
```

## Source directories

- 05D: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\external_support\main\results\V7_05D_external_paper_ready_summary_pack`
- 05C: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\external_support\main\audit\V7_05C_paderborn_saturation_boundary_audit`

## External regime role table

| dataset   | dataset_native_concept   | risk_regime   | main_evidence_role                                      | allowed_claim                                                                  | boundary   |
|:----------|:-------------------------|:--------------|:--------------------------------------------------------|:-------------------------------------------------------------------------------|:-----------|
| Aalto     |                          |               | class/health imbalance + coverage-repair positive case  | Do not claim CBI improves Aalto at the 20% over-compressed budget.             |            |
| Paderborn |                          |               | coverage-saturation negative control / specificity case | Do not present Paderborn as strong CBI repair evidence or as a failed dataset. |            |

## External trend-level support table

| dataset   | budget_or_fraction   | classifier   | concept_definition   | delta_bsm0   | delta_lowcov_le1   |   delta_density_risk |   delta_macro_f1 | delta_gmean   | delta_wrong_files   | trend_verdict   | boundary_note   | source_row_excerpt                                                                                                                                                             |
|:----------|:---------------------|:-------------|:---------------------|:-------------|:-------------------|---------------------:|-----------------:|:--------------|:--------------------|:----------------|:----------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Aalto     | 20%                  |              |                      |              |                    |             0.0012   |           0.1154 |               |                     |                 |                 | Dataset=Aalto; Budget=20%; Files=50; Random macro-F1=0.4161; Label-uniform macro-F1=0.5315; CBI-LUCF macro-F1=0.5114; Random→LU Δmacro-F1=0.1154; LU→CBI Δmacro-F1=-0.0201     |
| Aalto     | 40%                  |              |                      |              |                    |             0.0068   |           0.0868 |               |                     |                 |                 | Dataset=Aalto; Budget=40%; Files=100; Random macro-F1=0.5712; Label-uniform macro-F1=0.658; CBI-LUCF macro-F1=0.6699; Random→LU Δmacro-F1=0.0868; LU→CBI Δmacro-F1=0.0119      |
| Paderborn | 20%                  |              |                      |              |                    |             8.02e-07 |           0.0157 |               |                     |                 |                 | Dataset=Paderborn; Budget=20%; Files=320; Random macro-F1=0.539; Label-uniform macro-F1=0.5547; CBI-LUCF macro-F1=0.5517; Random→LU Δmacro-F1=0.0157; LU→CBI Δmacro-F1=-0.003  |
| Paderborn | 40%                  |              |                      |              |                    |             2.69e-18 |          -0.002  |               |                     |                 |                 | Dataset=Paderborn; Budget=40%; Files=640; Random macro-F1=0.5523; Label-uniform macro-F1=0.5503; CBI-LUCF macro-F1=0.5546; Random→LU Δmacro-F1=-0.002; LU→CBI Δmacro-F1=0.0042 |

## Claim lock

| claim                                                                                           | status                           | evidence                                                                                                                                  | writing_boundary                                                                         |
|:------------------------------------------------------------------------------------------------|:---------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------|
| External framework evaluation is paper-ready                                                    | PASS                             | Aalto and Paderborn are assigned distinct external roles: positive class/coverage repair and saturation negative control.                 | This is an external framework validation, not a new SOTA benchmark.                      |
| External stage-level claim gate is available                                                    | PASS                             | 05B status counts={'PASS': 7, 'PARTIAL': 2, 'DIRECTIONAL': 2, 'REVIEW': 1}                                                                | 20% cases may be directional or over-compressed; 40% is the cleaner external anchor.     |
| Paderborn saturation boundary audit supports negative-control interpretation                    | PASS_WITH_REFINED_INTERPRETATION | 05C status counts={'PASS': 5, 'PASS_WITH_REFINED_INTERPRETATION': 1}                                                                      | CBI and label-uniform select different files but both remain coverage-saturated.         |
| External datasets should be used for regime-aware generalization                                | PASS                             | Aalto shows class/health imbalance correction and 40% CBI repair; Paderborn shows near-zero BSM risk and covered-support residual errors. | Do not flatten the external story into a single average accuracy table.                  |
| External datasets have distinct regime-aware roles.                                             | PASS                             | role_table_datasets=['aalto', 'paderborn'].                                                                                               | Do not pool Aalto and Paderborn into a single averaged external benchmark.               |
| Aalto supports external positive / partial-positive stress-case interpretation.                 | PASS                             | Aalto rows found in external trend table.                                                                                                 | Aalto is not a complete cross-platform generalization proof; write as stress support.    |
| Paderborn supports coverage-saturation / domain-boundary interpretation.                        | PASS                             | Paderborn trend marker=True; 05C audit present=True.                                                                                      | Paderborn is a specificity/boundary case, not a CBI failure case.                        |
| External stage is paper-ready but should use 40% as cleaner anchor when 20% is over-compressed. | PASS                             | 05D paper-ready summary pack plus 05B/05C claim gates were consolidated.                                                                  | 20% cases may be partial/directional; avoid overclaiming extreme compression.            |
| No old failed external branch is used as current evidence.                                      | PASS                             | old_marker_count_in_05D_05C_text=0.                                                                                                       | If old markers are historical/boundary text only, keep them as forbidden-source caveats. |
| External support writing lock is ready.                                                         | PASS                             | 05D manifest status=PASS; 05C saturation audit present=True.                                                                              | Use as regime-aware support, not a single external SOTA benchmark.                       |

## Paper use

- Use Aalto as external positive/partial-positive stress support.
- Use Paderborn as coverage-saturation / specificity boundary support.
- Do not flatten them into one averaged external performance benchmark.
- Keep dataset-native concept remapping explicit.
