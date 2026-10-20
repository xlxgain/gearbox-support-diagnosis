# BSM Measurement Layer Writing Lock Paragraphs

## Recommended main-text paragraph: BSM as measurement layer

BSM is introduced as a file-level coverage-risk measurement layer rather than as a classifier. For each validation file, the audit asks how much same-concept support exists in the selected training files, where a concept is defined by the joint label-condition structure used in the MCC5 protocol. This transforms a single accuracy score into interpretable support-risk dimensions, including complete blind spots, low coverage, support thickness, and continuous density-risk.

## Recommended main-text paragraph: association with errors

Under baseline small-file sampling, BSM-defined risk is consistently associated with file-level errors. At the F40 setting, the BSM0 wrong-rate gap is 0.415 ± 0.040, the lowcov≤1 wrong-rate gap is 0.241 ± 0.060, and density-risk predicts wrong files with AUC 0.696 ± 0.026. The support-bucket audit gives the same interpretation in a discrete form: at F40, support0 files have wrong rate 0.673 ± 0.027, whereas support≥3 files have wrong rate 0.121 ± 0.044. These results support BSM as a risk-stratification metric for small-file diagnosis.

## Recommended main-text paragraph: controls and boundary

Negative controls and orthogonal interaction checks are used to avoid overclaiming. The evidence indicates that BSM is not merely random grouping or label-only class imbalance, and that BSM variables add predictive information beyond controls. However, this should be interpreted as audit evidence, not causal proof. BSM does not explain every error and does not by itself prescribe an optimal training set; instead, it provides the measurement layer that later enables CBI and Failure Anatomy.

## Forbidden wording

- Do not call BSM a classifier.
- Do not claim BSM proves causality.
- Do not claim BSM explains all diagnostic errors.
- Do not use CBI-intervened rows as the primary BSM-error association evidence.
- Do not say full label-speed-load is universally best on every metric.
