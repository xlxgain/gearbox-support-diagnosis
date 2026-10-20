# V7_02D BSM evidence pack key claims

## Status

```text
BSM evidence pack = READY_FOR_WRITING
02A BSM-error association = PASS
02B negative control = PASS_WITH_REFINEMENT
02C orthogonal interaction = PASS
```

## Claim gate

| claim                                                                                                                 | status               | evidence                                                                       | caveat                                                                                                           |
|:----------------------------------------------------------------------------------------------------------------------|:---------------------|:-------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------|
| BSM density-risk positively ranks file-level errors under baseline small-file sampling                                | PASS                 | AUC range=0.659-0.748; Spearman range=0.248-0.476                              | Claim anchored on random/label-uniform/condition-balanced baselines, not on CBI after intervention.              |
| BSM0 files have higher wrong rate than non-BSM0 files under baselines                                                 | PASS                 | BSM0 wrong-gap range=0.362-0.466                                               | BSM0 may disappear under CBI at higher budgets, so use baseline rows for this claim.                             |
| Full label-speed-load BSM is not explained by random placebo groupings                                                | PASS                 | full-minus-placebo AUC mean range=0.200-0.200; Spearman mean range=0.353-0.354 | Placebo controls are post-hoc grouping controls; they do not prove causality.                                    |
| BSM is not merely label-only class imbalance                                                                          | PASS                 | full-minus-label-only AUC=0.118; Spearman=0.215                                | Label-only BSM0 gap can be larger because unseen classes are extreme; density-risk/AUC is the cleaner evidence.  |
| Speed is the dominant MCC5 condition-fracture axis; load adds weaker incremental information                          | PASS_WITH_REFINEMENT | full-minus-label-speed AUC=0.016; Spearman=0.037                               | Do not claim full label-speed-load is universally best on every metric; label-speed is a strong partial concept. |
| BSM provides incremental wrong-risk information after controlling label, speed, load, selector, classifier and budget | PASS                 | baseline controls+BSM ΔAUC=0.090; ΔAP=0.143; Δlog-loss=-0.082                  | This is predictive/associational evidence, not causal proof.                                                     |

## Paper-ready statement

Across random, label-uniform and condition-balanced small-file baselines, density-aware BSM showed positive association with file-level errors. The baseline mean AUC range across budget levels was 0.659–0.748, and the mean density-risk Spearman range was 0.248–0.476. Negative-control analysis showed that the full label-speed-load BSM clearly outperformed placebo groupings, with an average AUC gain of 0.200 and an average density-risk Spearman gain of 0.354. After controlling for label, speed, load, selector, classifier, budget and fraction, adding BSM variables increased wrong-risk AUC by 0.090, average precision by 0.143, and reduced log-loss by 0.082 in baseline selectors.

## Chinese interpretation

在 random、label-uniform 和 condition-balanced 小文件基线下，density-aware BSM 与文件级错误呈稳定正相关。负对照表明 full label-speed-load BSM 明显强于随机 placebo 分组；正交调整分析进一步表明，在控制标签、速度、载荷、选择器、分类器和预算后，加入 BSM 变量仍能提高错误风险排序能力。

## Required caveats

```text
1. BSM is a risk-measurement layer, not a causal proof.
2. The strongest MCC5 partial concept is often label-speed, so speed is the dominant operating-condition fracture axis.
3. Do not claim full label-speed-load is universally best on every metric.
4. CBI high-budget rows may weaken or reverse simple BSM-error gradients because blind-spot risk has already been intervened on.
```

## Recommended manuscript placement

```text
Table BSM-1: baseline BSM-error association from 02A.
Table BSM-2: negative-control ablation from 02B.
Table BSM-3: orthogonal wrong-risk model from 02C.
Figure BSM-1: support bucket wrong-rate gradient.
Figure BSM-2: negative-control AUC gain.
Figure BSM-3: controls-only vs controls+BSM incremental AUC.
```
