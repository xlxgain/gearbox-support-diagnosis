# V7_05C Paderborn saturation boundary audit — refined interpretation

## Status

```text
V7_05C_PADERBORN_SATURATION_BOUNDARY_AUDIT = PASS_WITH_REFINED_INTERPRETATION
```

## Claim gate

| claim                                                                              | status                           | evidence                                                                                                                                                                                                                                 | caveat                                                                                                                                                                                                                                                                       |
|:-----------------------------------------------------------------------------------|:---------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Paderborn data contract is valid                                                   | PASS                             | fail_checks=[]                                                                                                                                                                                                                           | If FAIL, stop using Paderborn result until data contract is fixed.                                                                                                                                                                                                           |
| Paderborn is coverage-saturated under label-uniform/CBI at 20%/40%                 | PASS                             | max BSM0=0; max density-risk=8.04182e-07                                                                                                                                                                                                 | Thresholds are audit thresholds, not tuned model parameters.                                                                                                                                                                                                                 |
| Selected subsets cover all 16 dataset-native concepts                              | PASS                             | min n_selected_concepts=16; min files per concept=9                                                                                                                                                                                      | This explains why BSM0 is near zero.                                                                                                                                                                                                                                         |
| CBI and label-uniform differ in selected files, but both remain coverage-saturated | PASS_WITH_REFINED_INTERPRETATION | mean concept-count L1 delta=40.000; mean max abs concept delta=7.975; mean file Jaccard=0.271; min selected concepts=16; min files per concept=9; max BSM0=0; max density-risk=8.04182e-07; min support_ge3=1.000; min mean support=20.0 | CBI and label-uniform do not select identical files. The key point is that their differences occur inside an already adequate-support landscape: all 16 dataset-native concepts are covered and validation files remain in support_ge3, so large CBI repair is not expected. |
| Residual wrong files are mostly covered-support errors, not blind-spot errors      | PASS                             | mean wrong-share at support_ge3=1.000; max wrong-share at BSM0=0.000                                                                                                                                                                     | This supports feature-space/domain-shift residual interpretation.                                                                                                                                                                                                            |
| Feature-space audit is consistent with residual boundary/domain-shift errors       | PASS                             | wrong mean kNN distance=4.193, correct=2.888; wrong same-label ratio=0.348, correct=0.697                                                                                                                                                | This is descriptive, not causal proof.                                                                                                                                                                                                                                       |

## Refined conclusion

Paderborn should be treated as a **coverage-saturation negative control**, not as a failed external validation.

The audit supports five points:

```text
1. The data contract is valid:
   record_id, label_family4, condition_id, effective_split, and 63 C63 features are used correctly.

2. The label_family4 × condition_id concept space is saturated under 20%/40% budgets:
   label-uniform and CBI both achieve BSM0≈0, lowcov≈0, support_ge3≈1, and near-zero density-risk.

3. CBI and label-uniform do not merely select the same files:
   their file overlap is limited, and concept counts are redistributed.

4. However, both selections remain inside an adequate-support regime:
   all 16 concepts are covered and validation files are not blind/thin-support cases.

5. Residual errors are covered-support errors:
   wrong files occur at support_ge3 rather than BSM0, and feature-space kNN audit indicates larger distance and lower same-label neighborhood ratio for wrong files.
```

## Manuscript wording

Use the following wording:

> Paderborn provides a coverage-saturation negative control. Under the dataset-native `label_family4 × condition_id` concept space, both label-uniform sampling and CBI-LUCF cover all 16 concepts at 20%/40% budgets, driving BSM0 and density-risk to near zero. CBI-LUCF still selects substantially different files, but these differences occur inside an already adequate-support regime; consequently, the intervention yields only marginal recovery. Residual errors are therefore better interpreted as covered-but-feature-space-hard errors, consistent with bearing-disjoint domain shift or intrinsic feature-space ambiguity, rather than metadata coverage fracture.

## Chinese version

Paderborn 应被写成 coverage-saturation negative control，而不是失败的外部验证。在 dataset-native 的 `label_family4 × condition_id` 概念空间下，label-uniform 和 CBI-LUCF 在 20%/40% 预算下都覆盖了全部 16 个概念，使 BSM0 和 density-risk 接近 0。CBI-LUCF 仍然选择了相当不同的文件，但这些差异发生在已经充分覆盖的区间内，因此不会产生显著修复收益。残余错误更适合解释为 covered-but-feature-space-hard errors，即 bearing-disjoint domain shift 或特征空间边界问题，而不是 metadata coverage fracture。
