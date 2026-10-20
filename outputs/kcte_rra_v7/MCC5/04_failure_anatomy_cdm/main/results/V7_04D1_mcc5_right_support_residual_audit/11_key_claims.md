# V7_04D1 MCC5 right-support residual audit

## Status

```text
V7_04D1 = RIGHT_SUPPORT_RESIDUAL_ROUTE_AUDIT_READY
```

This step fixes the 04D limitation: 04D inspected persistent wrong files mainly under left-selector support. 04D1 joins both left-selector and right-selector support for each transition row and determines whether persistent wrong after CBI is already covered or still thin.

## Claim gate

| claim                                                                     | status   | evidence                                                                                              | caveat                                                                                       |
|:--------------------------------------------------------------------------|:---------|:------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|
| Left/right support join is complete                                       | PASS     | n_route_rows=25920; missing_right_support=0                                                           | This fixes the 04D left-support-only limitation.                                             |
| CBI changes right-side support relative to label-uniform                  | PASS     | weighted mean support delta right-left=0.0111                                                         | Support increase is a structural audit, not a performance claim.                             |
| Rescued events include explicit left-thin to right-covered support repair | PASS     | rescued left_thin→right_covered rate=0.0086; left_thin→right_thin rate=0.9705                         | A rescued file can be rescued without becoming fully covered in every repeat.                |
| Persistent wrong right-support route is quantified before 04E             | REVIEW   | persistent right_covered_ge3 weighted rate=0.0076; right_thin weighted rate=0.9924                    | If REVIEW, 04E must not overclaim feature-space residuals.                                   |
| 04E route decision is available                                           | PARTIAL  | mean persistent right_covered_ge3=0.0120; interpretations={'unresolved_coverage_deficit_dominant': 9} | This determines whether 04E should be full feature residual audit or limited residual audit. |
| Dynamic persistent class has right-support summary                        | PASS     | stable_persistent_wrong mean right_covered_ge3 rate=0.0157                                            | This is file-probability class summary; use route decision for 04E scope.                    |

## 04E route decision

| classifier         |   fraction |   budget |   n_persistent_rows |   right_covered_ge3_rate_weighted |   right_thin_rate_weighted |   mean_support_delta_weighted |   rate_left_thin_to_right_covered_weighted |   rate_left_thin_to_right_thin_weighted | residual_route_interpretation        | recommended_next_step                                                                 |
|:-------------------|-----------:|---------:|--------------------:|----------------------------------:|---------------------------:|------------------------------:|-------------------------------------------:|----------------------------------------:|:-------------------------------------|:--------------------------------------------------------------------------------------|
| LightGBM           |        0.2 |       29 |                 290 |                         0         |                   1        |                     0.0448276 |                                 0          |                                1        | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| LightGBM           |        0.4 |       58 |                 137 |                         0         |                   1        |                     0.189781  |                                 0          |                                0.970803 | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| LightGBM           |        0.6 |       86 |                  91 |                         0.043956  |                   0.956044 |                     0.428571  |                                 0.010989   |                                0.791209 | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| LogisticRegression |        0.2 |       29 |                 306 |                         0         |                   1        |                     0.0588235 |                                 0          |                                1        | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| LogisticRegression |        0.4 |       58 |                 150 |                         0         |                   1        |                     0.106667  |                                 0          |                                0.973333 | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| LogisticRegression |        0.6 |       86 |                 158 |                         0.0316456 |                   0.968354 |                     0.278481  |                                 0.0316456  |                                0.753165 | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| SVM_RBF            |        0.2 |       29 |                 305 |                         0         |                   1        |                     0.0360656 |                                 0          |                                1        | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| SVM_RBF            |        0.4 |       58 |                 143 |                         0         |                   1        |                     0.0769231 |                                 0          |                                0.958042 | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |
| SVM_RBF            |        0.6 |       86 |                 123 |                         0.0325203 |                   0.96748  |                     0.227642  |                                 0.00813008 |                                0.796748 | unresolved_coverage_deficit_dominant | 04E should be scoped as limited feature audit; keep coverage deficit as main residual |

## Interpretation

Allowed:

```text
Persistent wrong files are now separated by left/right support route.
04E scope depends on the right-support route of persistent wrong events.
```

Forbidden:

```text
Persistent wrong files are feature-space residuals without checking right support.
CBI solved coverage for all persistent errors.
```
