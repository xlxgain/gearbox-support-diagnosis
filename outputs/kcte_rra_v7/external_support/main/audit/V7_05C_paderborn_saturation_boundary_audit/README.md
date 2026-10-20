# V7_05C_paderborn_saturation_boundary_audit

## 做什么

本步骤不重新训练。它审计 Paderborn 外部结果弱的原因，检查是否存在：

```text
1. 数据合同错误；
2. split / record_id / bearing-code-disjoint 错误；
3. C63 特征缺漏；
4. selected files 越界；
5. BSM 饱和；
6. label-uniform 与 CBI 没有足够 coverage 差异；
7. 残余错误是否主要发生在 support_ge3 的 covered files。
```

## 输入

```text
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv
split_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\02_splits\paderborn_fixed_split_assignments.csv
source_05A_paderborn_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\external_support\main\results\V7_05A_external_crossplatform_cbi_2budget_3clf\Paderborn
```

## 输出

```text
01_data_contract_audit.csv
02_split_profile.csv
03_label_condition_concept_profile.csv
04_bsm_saturation_summary.csv
05_selected_concept_profile_by_run.csv
06_selector_difference_labeluniform_cbi.csv
07_val_support_by_run.csv
08_wrong_by_support_bucket.csv
09_wrong_support_association.csv
10_confusion_long.csv
11_knn_feature_space_audit.csv
12_knn_feature_space_summary.csv
13_paderborn_boundary_claim_gate.csv
14_key_claims.md
```

## Claim gate

| claim                                                                         | status   | evidence                                                                                      | caveat                                                                                      |
|:------------------------------------------------------------------------------|:---------|:----------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------|
| Paderborn data contract is valid                                              | PASS     | fail_checks=[]                                                                                | If FAIL, stop using Paderborn result until data contract is fixed.                          |
| Paderborn is coverage-saturated under label-uniform/CBI at 20%/40%            | PASS     | max BSM0=0; max density-risk=8.04182e-07                                                      | Thresholds are audit thresholds, not tuned model parameters.                                |
| Selected subsets cover all 16 dataset-native concepts                         | PASS     | min n_selected_concepts=16; min files per concept=9                                           | This explains why BSM0 is near zero.                                                        |
| CBI and label-uniform have limited concept-level room to differ               | REVIEW   | mean concept-count L1 delta=40.000; mean max abs concept delta=7.975; mean file Jaccard=0.271 | Large file changes can still occur, but the concept support landscape is already saturated. |
| Residual wrong files are mostly covered-support errors, not blind-spot errors | PASS     | mean wrong-share at support_ge3=1.000; max wrong-share at BSM0=0.000                          | This supports feature-space/domain-shift residual interpretation.                           |
| Feature-space audit is consistent with residual boundary/domain-shift errors  | PASS     | wrong mean kNN distance=4.193, correct=2.888; wrong same-label ratio=0.348, correct=0.697     | This is descriptive, not causal proof.                                                      |
