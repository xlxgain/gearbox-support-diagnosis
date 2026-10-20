# V7 BSM Measurement Layer Writing Lock Source Brief

> Scope: MCC5 BSM coverage-risk measurement layer, consolidated from V7_02D.

## Status

```text
status=PASS
paper_verdict=LOCKED_FOR_WRITING
paper_position=BSM measurement layer; not a classifier or causal proof.
missing_key_files=0
```

## Source directory

`${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02D_mcc5_bsm_evidence_pack`

## Main summary

| evidence_block                 | fraction   |   budget | bsm0_wrong_gap   | lowcov_le1_wrong_gap   | spearman_support_vs_wrong   | density_auc_predict_wrong   | main_message                                                                                                            |
|:-------------------------------|:-----------|---------:|:-----------------|:-----------------------|:----------------------------|:----------------------------|:------------------------------------------------------------------------------------------------------------------------|
| baseline_bsm_error_association | 0.2        |       29 | 0.466 ± 0.025    | 0.404 ± 0.032          | -0.476 ± 0.027              | 0.748 ± 0.015               | BSM0 / low coverage / density risk are associated with higher file-level wrong rate under baseline small-file sampling. |
| baseline_bsm_error_association | 0.4        |       58 | 0.415 ± 0.040    | 0.241 ± 0.060          | -0.341 ± 0.043              | 0.696 ± 0.026               | BSM0 / low coverage / density risk are associated with higher file-level wrong rate under baseline small-file sampling. |
| baseline_bsm_error_association | 0.6        |       86 | 0.362 ± 0.095    | 0.190 ± 0.059          | -0.248 ± 0.066              | 0.659 ± 0.042               | BSM0 / low coverage / density risk are associated with higher file-level wrong rate under baseline small-file sampling. |
| orthogonal_interaction         | all        |          |                  |                        |                             | 0.790 ± 0.056               | Controls plus BSM improve wrong-file prediction relative to controls alone; BSM carries non-redundant risk information. |

## Claim lock

| claim                                                                                                                 | status               | evidence                                                                       | writing_boundary                                                                                                 |
|:----------------------------------------------------------------------------------------------------------------------|:---------------------|:-------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------|
| BSM density-risk positively ranks file-level errors under baseline small-file sampling                                | PASS                 | AUC range=0.659-0.748; Spearman range=0.248-0.476                              | Claim anchored on random/label-uniform/condition-balanced baselines, not on CBI after intervention.              |
| BSM0 files have higher wrong rate than non-BSM0 files under baselines                                                 | PASS                 | BSM0 wrong-gap range=0.362-0.466                                               | BSM0 may disappear under CBI at higher budgets, so use baseline rows for this claim.                             |
| Full label-speed-load BSM is not explained by random placebo groupings                                                | PASS                 | full-minus-placebo AUC mean range=0.200-0.200; Spearman mean range=0.353-0.354 | Placebo controls are post-hoc grouping controls; they do not prove causality.                                    |
| BSM is not merely label-only class imbalance                                                                          | PASS                 | full-minus-label-only AUC=0.118; Spearman=0.215                                | Label-only BSM0 gap can be larger because unseen classes are extreme; density-risk/AUC is the cleaner evidence.  |
| Speed is the dominant MCC5 condition-fracture axis; load adds weaker incremental information                          | PASS_WITH_REFINEMENT | full-minus-label-speed AUC=0.016; Spearman=0.037                               | Do not claim full label-speed-load is universally best on every metric; label-speed is a strong partial concept. |
| BSM provides incremental wrong-risk information after controlling label, speed, load, selector, classifier and budget | PASS                 | baseline controls+BSM ΔAUC=0.090; ΔAP=0.143; Δlog-loss=-0.082                  | This is predictive/associational evidence, not causal proof.                                                     |
| BSM gives a measurable risk stratification signal across F20/F40/F60 baseline settings.                               | PASS                 | BSM0 wrong-gap range=0.362-0.466; density-risk AUC range=0.659-0.748.          | Association evidence only; do not claim BSM is a complete causal explanation of all errors.                      |
| Wrong-rate decreases as same-concept support thickens.                                                                | PASS                 | support0 wrong rate exceeds support≥3 in 3/3 fraction settings.                | Use as support-gradient evidence; do not overstate perfect monotonicity for every intermediate bucket.           |
| Full label-condition BSM is not a random grouping artifact.                                                           | PASS                 | Negative-control table includes placebo-preserve-full-distribution row.        | Placebo controls rule out one artifact class; they do not prove causality.                                       |
| BSM features add non-redundant information beyond control variables.                                                  | PASS                 | controls_plus_bsm delta AUC=0.079; delta AP=0.134.                             | This is predictive orthogonality evidence, not a deployable failure predictor claim.                             |

## Paper use

- Use BSM as the measurement layer before CBI and Failure Anatomy.
- Write association and risk stratification, not causality.
- Use baseline small-file sampling rows for BSM-error association.
- Use controls and caveats to avoid overclaiming label-condition dominance.
