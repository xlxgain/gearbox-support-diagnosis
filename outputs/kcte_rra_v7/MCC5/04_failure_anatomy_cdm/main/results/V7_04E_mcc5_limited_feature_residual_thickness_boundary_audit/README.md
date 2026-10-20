# V7_04E_mcc5_limited_feature_residual_thickness_boundary_audit

## 做什么

04E 不是强行证明 MCC5 进入补强阶段，而是在 04D1/04D2 的边界下做 limited feature audit：

```text
主结论：MCC5 persistent residual 仍是 support-thickness deficit。
补充审计：feature-space difficulty 是否作为次级残余信号存在。
```

## 输入

```text
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv
dir_04a = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank
dir_04d2 = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D2_mcc5_thin_support_refinement_audit
```

## 输出

```text
01_file_feature_vectors.csv
02_selector_feature_gap_bank.csv
03_left_right_feature_gap_wide.csv
04_feature_gap_refinement_bank.csv
05_feature_gap_by_transition_state.csv
06_persistent_vs_rescued_feature_gap.csv
07_right_covered_persistent_subset.csv
08_feature_gap_concept_map.csv
09_cdm_boundary_diagnosis_table.csv
10_feature_residual_claim_gate.csv
11_key_claims.md
```

## Claim gate

| claim                                                                 | status   | evidence                                                                                                        | caveat                                                                                |
|:----------------------------------------------------------------------|:---------|:----------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|
| Feature residual audit bank is available                              | PASS     | n_bank_rows=8640                                                                                                | Rows are transition-repeat records joined with right-selector feature-space support.  |
| MCC5 persistent residual remains support-thickness dominated          | PASS     | persistent mean right support=1.1550; persistent thin_unresolved_no_improvement=0.5901                          | This keeps MCC5 in the 补厚 boundary, not a full 补强 boundary.                           |
| Feature-space difficulty is quantified as a secondary residual signal | PASS     | persistent-rescued Δnn_same_label_dist=0.6617; Δsame_label_weak=0.0251                                          | If PARTIAL, do not use feature-space as a main MCC5 explanation.                      |
| Right-covered persistent residual subset is explicitly bounded        | PASS     | right-covered persistent rows=13                                                                                | If small, covered feature-space residual is only a limited audit, not the main claim. |
| CDM boundary diagnosis is support-thickness-first for MCC5            | PASS     | diagnosis_counts={'support_thickness_deficit_dominant': 6, 'limited_representation_gap_in_covered_residual': 3} | Use Paderborn, not MCC5, as the main representation-strength boundary case.           |
