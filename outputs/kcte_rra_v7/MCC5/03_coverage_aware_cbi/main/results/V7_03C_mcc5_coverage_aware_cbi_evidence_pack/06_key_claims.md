# V7_03C CBI evidence pack key claims

## Status

```text
V7_03B same-budget selector comparison = DONE
V7_03C CBI evidence pack = READY_FOR_WRITING
Primary decision = CBI-PASS, with lowcov_le1 blind-to-thin caveat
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

## Paper-ready English statement

In the same-budget comparison, CBI-LUCF consistently improved file-level reliability over label-uniform random across three classifiers and three file budgets. The gain range was 0.007–0.084 for file accuracy, 0.006–0.078 for macro-F1, and 0.011–0.144 for G-mean. At the same time, CBI-LUCF reduced blind-spot BSM0 risk by 0.029–0.136 and density-aware coverage risk by 0.030–0.064. The low-coverage component showed a budget-dependent blind-to-thin trade-off, so BSM0, lowcov and density-risk should be reported separately.

## 中文解释

在同预算、同 train_pool、同 C63 特征和同分类器条件下，CBI-LUCF 相对 label-uniform random 稳定提升文件级诊断可靠性，同时降低 BSM0 完全盲区风险和 density-aware coverage risk。需要谨慎的是，极小预算下 CBI-LUCF 会优先消除 complete blind concepts，因此可能把风险从 blind spot 转移为 thin support；这正是 BSM0 与 lowcov 分量需要分开报告的原因。

## Required caveats

```text
1. Do not write that CBI improves every coverage component monotonically.
2. Report BSM0 and lowcov separately because CBI can convert blind spots into thin support.
3. CBI is a same-budget intervention on selected training files, not a new classifier.
4. Final claims should be file-level, not window-level.
5. Remaining CBI errors should be explained later by Failure Anatomy.
```

## Recommended manuscript placement

```text
Table CBI-1: same-budget main summary.
Table CBI-2: paired CBI vs label-uniform delta.
Table CBI-3: CBI vs all baseline delta.
Figure CBI-1: macro-F1 gain vs label-uniform.
Figure CBI-2: BSM risk reduction vs label-uniform.
Figure CBI-3: budget response under CBI-LUCF.
```
