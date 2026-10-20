# V7_04D2_mcc5_thin_support_refinement_audit

## 做什么

04D1 发现 MCC5 的 persistent wrong 主要仍是 right-thin。04D2 进一步检查 CBI 是否在 thin support 内部改善了 support structure：

```text
support0 -> support1/2
support1 -> support2
density-risk decrease
thin_internal_refinement
thin_to_covered conversion
```

## 输入

```text
dir_04d1 = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D1_mcc5_right_support_residual_audit
```

## 输出

```text
01_thin_support_refinement_bank.csv
02_state_thin_refinement_summary.csv
03_support_step_distribution.csv
04_rescued_vs_persistent_comparison.csv
05_dynamic_class_thin_refinement_summary.csv
06_concept_thin_refinement_map.csv
07_file_thin_refinement_summary.csv
08_thin_refinement_claim_gate.csv
09_key_claims.md
```

## Claim gate

| claim                                                                                       | status   | evidence                                                                               | caveat                                                                                                    |
|:--------------------------------------------------------------------------------------------|:---------|:---------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------|
| Thin-support refinement bank is available                                                   | PASS     | n_focus_transition_rows=8640                                                           | Rows are transition-repeat records for label_uniform→CBI.                                                 |
| Rescued events are better described as thin-support refinement than full covered conversion | PASS     | rescued thin_improved_any=0.5641; thin_internal_refined=0.5555; thin_to_covered=0.0086 | This refines the 04D1 interpretation: not all repair reaches support_ge3.                                 |
| Rescued events show stronger thin-refinement signal than persistent wrong events            | PASS     | mean rescued-persistent thin_refined_rate Δ=0.2314; support_delta Δ=0.3949             | If PARTIAL, rescue may be driven by selector composition rather than measurable support-thickness change. |
| Persistent wrong remains dominated by unresolved thin-support deficit                       | PASS     | persistent thin_unresolved_no_improvement=0.6471; mean right support=0.9090            | This means 04E must be scoped cautiously and CDM should emphasize support thickening.                     |
| Regressed events are monitored for support sacrifice                                        | PASS     | regressed row share=0.1095; regressed support_decreased_rate=0.4704                    | Report as safety counterweight; do not hide trade-offs.                                                   |
