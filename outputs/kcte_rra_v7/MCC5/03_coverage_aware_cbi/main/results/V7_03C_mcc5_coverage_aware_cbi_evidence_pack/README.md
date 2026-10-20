# V7_03C_mcc5_coverage_aware_cbi_evidence_pack

## 做什么

本步骤不重新训练模型。它读取 03B same-budget selector comparison 的 metric-by-run-with-BSM 表，整理出 CBI 章节可直接使用的 paired delta、claim gate 和论文图。

## 输入

```text
source_03B_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel
metric_by_run = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel\06_metric_by_run_with_bsm.csv
paper_summary = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel\07_paper_metric_summary_with_bsm.csv
```

## 输出

```text
01_table_cbi_samebudget_main.csv
02_table_cbi_vs_label_uniform_delta.csv
03_table_cbi_vs_all_baselines_delta.csv
04_table_budget_response_cbi_lucf.csv
05_table_cbi_claim_gate.csv
06_key_claims.md
fig_CBI1_metric_delta_vs_label_uniform.png
fig_CBI2_bsm_risk_reduction.png
fig_CBI3_budget_response.png
run_manifest.json
output_hashes.csv
```

## Claim gate

| claim                                                                              | status           | evidence                                                                       | caveat                                                                                                                                |
|:-----------------------------------------------------------------------------------|:-----------------|:-------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|
| CBI-LUCF improves file-level accuracy over label-uniform random at the same budget | PASS             | Δfile_acc range=0.007 to 0.084                                                 | Primary controlled baseline is label_uniform_random; random and condition-balanced are reported separately.                           |
| CBI-LUCF improves macro-F1 and G-mean across classifiers and budgets               | PASS             | Δmacro-F1 range=0.006 to 0.078; ΔG-mean range=0.011 to 0.144                   | Use file-level metrics, not window-level accuracy.                                                                                    |
| CBI-LUCF reduces wrong-file count over label-uniform random                        | PASS             | wrong-file reduction range=0.350 to 4.050                                      | improvement_n_wrong_files is baseline minus CBI, so positive means fewer wrong files.                                                 |
| CBI-LUCF reduces blind-spot BSM0 risk over label-uniform random                    | PASS             | BSM0 reduction range=0.029 to 0.136                                            | At 40% and 60%, CBI can drive BSM0 to zero; remaining error requires Failure Anatomy.                                                 |
| CBI-LUCF reduces density-aware coverage risk over label-uniform random             | PASS             | density-risk reduction range=0.030 to 0.064                                    | density-risk is lower-is-better; positive improvement is baseline minus CBI.                                                          |
| CBI-LUCF may trade blind spots for thin support at very small budgets              | PASS_WITH_CAVEAT | lowcov_le1 improvement range=-0.075 to 0.209; positive rows=3, negative rows=6 | Do not claim all coverage-risk components improve monotonically; report BSM0 and lowcov separately.                                   |
| CBI-LUCF does not rely on label-count sacrifice relative to label-uniform random   | PASS             | label-count-range improvement range=0.000 to 0.000                             | label_count_range is a sanity check; final no-sacrifice should also inspect per-label recall in Failure Anatomy/robustness if needed. |
| CBI-LUCF is directionally favorable against all three baselines                    | PARTIAL          |                                                                                | If marked PARTIAL, anchor main claim on label-uniform random and discuss baseline-specific exceptions.                                |

## 使用原则

这些表用于 Coverage-aware / CBI 章节。BSM 章节使用 02D evidence pack。Failure Anatomy 章节用于解释 remaining wrong files 和 CBI 后残余错误。
