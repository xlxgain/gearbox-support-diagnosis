# External Support Writing Lock Paragraphs

## Recommended main-text paragraph: role

The external datasets are used for regime-aware support rather than for a pooled cross-machine benchmark. Each external dataset is first mapped into a dataset-native concept ontology, and the interpretation is based on within-dataset trends across Random, Label-uniform, and CBI-LUCF rather than on a single averaged external accuracy score.

## Recommended main-text paragraph: Aalto

Aalto should be written as an external positive or partial-positive stress case. Its role is to test whether the framework can separate label-prior or health/class imbalance correction from coverage-aware repair under a dataset-native concept definition. The cleanest external anchor is the 40% budget; 20% may be reported as an extreme-compression setting when needed.

## Recommended main-text paragraph: Paderborn

Paderborn should be written as a coverage-saturation / domain-boundary case, not as a CBI failure. When metadata concepts are already covered, BSM correctly reports low coverage risk, and CBI has little room to improve concept-level coverage. Residual errors should therefore be discussed as covered-support residuals or feature/domain-shift boundaries rather than blind-spot failures.

## Recommended main-text paragraph: boundary

This external module supports the specificity of the CRF interpretation: the framework detects different regimes rather than forcing every dataset into the same coverage-fracture story. The external results should not be claimed as universal cross-platform generalization or SOTA benchmarking.

## Forbidden wording

- Do not average Aalto and Paderborn into one external accuracy benchmark.
- Do not claim universal cross-platform generalization.
- Do not call Paderborn a CBI failure case.
- Do not use old failed AF2/Aalto or old V6 outputs as current evidence.
- Do not ignore dataset-native concept remapping.
