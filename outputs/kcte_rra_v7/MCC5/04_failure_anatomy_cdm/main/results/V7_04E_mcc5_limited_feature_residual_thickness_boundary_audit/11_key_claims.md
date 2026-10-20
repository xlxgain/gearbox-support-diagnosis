# V7_04E MCC5 limited feature residual and thickness-boundary audit

## Status

```text
V7_04E = LIMITED_FEATURE_RESIDUAL_THICKNESS_BOUNDARY_AUDIT_READY
```

This step follows the 04D1/04D2 boundary: MCC5 persistent residuals remain mostly right-thin, so feature-space residual analysis is limited and secondary. The main CDM action for MCC5 is support thickening.

## Claim gate

| claim                                                                 | status   | evidence                                                                                                        | caveat                                                                                |
|:----------------------------------------------------------------------|:---------|:----------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|
| Feature residual audit bank is available                              | PASS     | n_bank_rows=8640                                                                                                | Rows are transition-repeat records joined with right-selector feature-space support.  |
| MCC5 persistent residual remains support-thickness dominated          | PASS     | persistent mean right support=1.1550; persistent thin_unresolved_no_improvement=0.5901                          | This keeps MCC5 in the 补厚 boundary, not a full 补强 boundary.                           |
| Feature-space difficulty is quantified as a secondary residual signal | PASS     | persistent-rescued Δnn_same_label_dist=0.6617; Δsame_label_weak=0.0251                                          | If PARTIAL, do not use feature-space as a main MCC5 explanation.                      |
| Right-covered persistent residual subset is explicitly bounded        | PASS     | right-covered persistent rows=13                                                                                | If small, covered feature-space residual is only a limited audit, not the main claim. |
| CDM boundary diagnosis is support-thickness-first for MCC5            | PASS     | diagnosis_counts={'support_thickness_deficit_dominant': 6, 'limited_representation_gap_in_covered_residual': 3} | Use Paderborn, not MCC5, as the main representation-strength boundary case.           |

## Boundary diagnosis table

| classifier         |   fraction |   budget |   persistent_mean_right_support |   persistent_thin_unresolved_no_improvement_rate |   persistent_feature_same_label_weak_rate |   persistent_minus_rescued_nn_same_label_dist |   persistent_minus_stable_nn_same_label_dist |   right_covered_persistent_rows | boundary_diagnosis                             | cdm_action                                                         |
|:-------------------|-----------:|---------:|--------------------------------:|-------------------------------------------------:|------------------------------------------:|----------------------------------------------:|---------------------------------------------:|--------------------------------:|:-----------------------------------------------|:-------------------------------------------------------------------|
| LightGBM           |        0.2 |       29 |                        0.351724 |                                         0.765517 |                                         1 |                                     1.49538   |                                    1.33941   |                               0 | support_thickness_deficit_dominant             | 补厚: targeted support thickening for thin label-speed-load concepts |
| LightGBM           |        0.4 |       58 |                        1.14599  |                                         0.576642 |                                         1 |                                    -0.0625594 |                                   -0.0871813 |                               0 | support_thickness_deficit_dominant             | 补厚: targeted support thickening for thin label-speed-load concepts |
| LightGBM           |        0.6 |       86 |                        2.03297  |                                         0.318681 |                                         1 |                                    -0.212545  |                                    0.0744292 |                               4 | limited_representation_gap_in_covered_residual | 补强: representation/feature-space audit for covered residual subset |
| LogisticRegression |        0.2 |       29 |                        0.382353 |                                         0.761438 |                                         1 |                                     1.56999   |                                    1.25973   |                               0 | support_thickness_deficit_dominant             | 补厚: targeted support thickening for thin label-speed-load concepts |
| LogisticRegression |        0.4 |       58 |                        1.13333  |                                         0.64     |                                         1 |                                     0.785851  |                                    0.0573491 |                               0 | support_thickness_deficit_dominant             | 补厚: targeted support thickening for thin label-speed-load concepts |
| LogisticRegression |        0.6 |       86 |                        2.03165  |                                         0.35443  |                                         1 |                                     0.263744  |                                   -0.0466665 |                               5 | limited_representation_gap_in_covered_residual | 补强: representation/feature-space audit for covered residual subset |
| SVM_RBF            |        0.2 |       29 |                        0.360656 |                                         0.777049 |                                         1 |                                     1.04754   |                                    1.23525   |                               0 | support_thickness_deficit_dominant             | 补厚: targeted support thickening for thin label-speed-load concepts |
| SVM_RBF            |        0.4 |       58 |                        1.11888  |                                         0.629371 |                                         1 |                                     0.549428  |                                    0.0962027 |                               0 | support_thickness_deficit_dominant             | 补厚: targeted support thickening for thin label-speed-load concepts |
| SVM_RBF            |        0.6 |       86 |                        1.8374   |                                         0.487805 |                                         1 |                                     0.518439  |                                    0.135034  |                               4 | limited_representation_gap_in_covered_residual | 补强: representation/feature-space audit for covered residual subset |

## Interpretation

Allowed:

```text
MCC5 persistent residual is support-thickness dominated.
Feature-space difficulty can be audited as a secondary residual signal, but it is not the main MCC5 boundary.
For MCC5, CDM suggests targeted support thickening; for Paderborn, coverage saturation makes representation/domain-shift strengthening the main follow-up.
```

Forbidden:

```text
MCC5 residual is mainly covered-but-feature-hard.
CBI moves most MCC5 residuals to covered support.
Feature-space gap proves a physical mechanism.
```
