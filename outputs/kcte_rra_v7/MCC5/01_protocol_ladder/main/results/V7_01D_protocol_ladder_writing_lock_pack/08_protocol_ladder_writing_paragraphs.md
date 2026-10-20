# Protocol Ladder Writing Lock Paragraphs

## Recommended main-text paragraph: setup

We designed the protocol ladder as a reliability audit chain rather than as a set of interchangeable evaluation settings. The formal MCC5 input was fixed to the raw-locked C63_no_constant_time representation, with public feature-contract validation confirming 63 classifier features and a 144/48/48 train-pool/validation/test file split. The ladder then progressively tightened the reliability claim from a window-random optimistic reference to strict file-level evaluation and finally to same-budget small-file interventions.

## Recommended main-text paragraph: R1 to R2

The window-random reference produced high window-level performance, but its file-level implication was misleading because windows from the same physical file could appear in both train and evaluation subsets. After aggregating the leaked window-random predictions at the file level, the apparent accuracy reached 0.9964. Under the strict file-level countercheck, where train_pool files were separated from validation files, the file-level accuracy was 0.8802, corresponding to a -0.1161 drop relative to leaked file aggregation. Thus, the first ladder step shows that optimistic window-level evidence cannot be directly interpreted as file-level diagnostic reliability.

## Recommended main-text paragraph: R3 to R4

Under the F40 small-file budget, random file selection exposed a coverage fracture: the mean BSM0 rate was 0.2271 and the mean file-level accuracy was 0.6188. Label-uniform selection improved both coverage and reliability but still left complete blind spots (BSM0=0.1552). In contrast, CBI-LUCF eliminated complete blind spots (BSM0=0.0000) and further improved file-level accuracy to 0.7438. This demonstrates that the R4 improvement is not merely a consequence of label balancing, but reflects the value of repairing joint label-condition support under the same file budget.

## Recommended main-text paragraph: boundary

The protocol ladder should not be read as a new classifier or as a deployable optimal sampler. Its function is to audit how reliability claims change when evaluation assumptions are tightened and when measured coverage-risk is manipulated under the same budget. The R4 result repairs complete blind spots, but it does not imply uniform thickening of all concepts: the CBI setting still exhibits a fixed-budget breadth-density trade-off, with lowcov≤1=0.7667 and support≥3=0.0000. This boundary is important for connecting the protocol ladder to the later Failure Anatomy and Coverage Deficiency Map analyses.

## Forbidden wording

- Do not call the protocol ladder a new classifier.
- Do not report R1 window-random as formal file-level reliability.
- Do not claim CBI is a deployable optimal sampler.
- Do not claim CBI fully repairs every coverage dimension.
- Do not imply test files were used in selection, tuning, or BSM target construction.
