# Coverage-aware / CBI Writing Lock Paragraphs

## Recommended main-text paragraph: role

Coverage-aware CBI is used as a same-budget controlled intervention rather than as a new classifier or an accuracy-rescue sampler. All compared selectors draw the same number of training files from the same train_pool, use the same C63 features and classifiers, and are evaluated under the same strict file-level protocol. The intervention objective contains no validation/test accuracy and no test information; it only manipulates metadata-level label-condition coverage.

## Recommended main-text paragraph: label-uniform control

Against the label-uniform controlled baseline, CBI-LUCF produces consistent file-level reliability gains while reducing BSM-defined risk. At the F40 setting, the mean improvement over label-uniform is approximately Δfile-accuracy=0.063, Δmacro-F1=0.056, ΔG-mean=0.065, with BSM0 reduction=0.136 and density-risk reduction=0.064. This supports the interpretation that the intervention is not merely class balancing, but a controlled repair of joint label-condition support.

## Recommended main-text paragraph: expanded baselines and boundary

The partial-condition baseline patch tests whether CBI's gains can be reduced to simpler label-speed, label-load, or condition-balanced rules. The result should be written with refined language: CBI remains favorable in coverage-risk and generally favorable in reliability, but it is not uniformly superior on every metric and every expanded baseline. Therefore, the paper should present CBI as evidence that BSM-measured risk is controllable and operationally consequential, not as a universal optimal sampler.

## Recommended main-text paragraph: bridge

CBI repairs one measurable source of coverage-risk, but it does not explain all residual wrong files. This is why the framework proceeds to Failure Anatomy and the Coverage Deficiency Map: after coverage intervention, remaining errors must be audited as support-thickness deficits, covered but hard cases, or representation/domain boundaries.

## Forbidden wording

- Do not call CBI a deployable optimal sampler.
- Do not call CBI a new classifier.
- Do not claim CBI uses validation/test accuracy or target concepts.
- Do not claim all partial-condition baseline comparisons are uniformly positive.
- Do not claim CBI explains or solves all residual errors.
