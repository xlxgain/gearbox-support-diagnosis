# V7_05A external cross-platform CBI/BSM validation

## Status

```text
External datasets: Aalto + Paderborn
Budgets: 20%, 40%
Repeats: 20
Classifiers: LightGBM, SVM_RBF, LogisticRegression
Main selector: cbi_lucf_v1
Primary baseline: label_uniform_random
BSM metrics: included in all metric summaries
```

## Claim gate

| dataset   | claim                                                                              | status   | evidence                                                                      | caveat                                                                                |
|:----------|:-----------------------------------------------------------------------------------|:---------|:------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|
| Aalto     | CBI-LUCF improves file-level reliability over label-uniform random at equal budget | PARTIAL  | Δmacro-F1=-0.036 to 0.019; ΔG-mean=-0.040 to 0.021; Δfile_acc=-0.031 to 0.018 | External datasets are cross-platform support; do not overclaim SOTA.                  |
| Aalto     | CBI-LUCF reduces BSM blind/density risk over label-uniform random                  | PASS     | BSM0 reduction=0.003 to 0.016; density-risk reduction=0.001 to 0.007          | BSM0/density-risk are lower-is-better; positive improvement means baseline minus CBI. |
| Aalto     | CBI-LUCF does not rely on label-count sacrifice                                    | PASS     | label-count-range improvement=0.000 to 0.000                                  | If REVIEW, inspect per-label recall before writing strong no-sacrifice claim.         |
| Paderborn | CBI-LUCF improves file-level reliability over label-uniform random at equal budget | PARTIAL  | Δmacro-F1=-0.018 to 0.007; ΔG-mean=-0.029 to 0.015; Δfile_acc=-0.023 to 0.013 | External datasets are cross-platform support; do not overclaim SOTA.                  |
| Paderborn | CBI-LUCF reduces BSM blind/density risk over label-uniform random                  | PARTIAL  | BSM0 reduction=0.000 to 0.000; density-risk reduction=0.000 to 0.000          | BSM0/density-risk are lower-is-better; positive improvement means baseline minus CBI. |
| Paderborn | CBI-LUCF does not rely on label-count sacrifice                                    | PASS     | label-count-range improvement=0.000 to 0.000                                  | If REVIEW, inspect per-label recall before writing strong no-sacrifice claim.         |

## Use in paper

Use this as cross-platform external support, not as a replacement for the MCC5 main evidence chain. If any classifier/dataset row is PARTIAL, report it as directional external support rather than forcing a universal claim.
