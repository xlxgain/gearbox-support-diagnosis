# V7_03B_mcc5_samebudget_selector_3clf_3budget

## 做什么

MCC5 V7 same-budget selector comparison。

在相同 train_pool、相同 C63_no_constant_time 特征、相同分类器、相同预算比例下，只改变 selected training files 的 coverage structure，比较诊断性能与 BSM 风险指标。

## Selectors

```text
random_budget, label_uniform_random
```

## Classifiers

```text
LightGBM
```

## Fractions

```text
0.2
```

## 评价分

```text
file_acc：越大越好
file_macro_f1：越大越好
file_balanced_acc：越大越好
file_gmean：越大越好
n_wrong_files：越小越好
```

## BSM 指标

```text
bsm0_rate：越小越好
support0_reachable_rate：越小越好
lowcov_le1_rate：越小越好
lowcov_le2_rate：越小越好
density_risk_a1p0：越小越好
mean_support_count：越大越好
support_ge3_rate：越大越好
label_count_range：越小越好
```

## BSM 摘要预览

```text
            selector  fraction  budget  n_repeats  bsm0_rate_mean  bsm0_rate_std  support0_reachable_rate_mean  support0_reachable_rate_std  support1_rate_mean  support1_rate_std  support2_rate_mean  support2_rate_std  support_ge3_rate_mean  support_ge3_rate_std  lowcov_le1_rate_mean  lowcov_le1_rate_std  lowcov_le2_rate_mean  lowcov_le2_rate_std  mean_support_count_mean  mean_support_count_std  density_risk_a1p0_mean  density_risk_a1p0_std  label_count_range_mean  label_count_range_std
label_uniform_random       0.2      29          1        0.541667            0.0                      0.541667                          0.0            0.333333                0.0            0.104167                0.0               0.020833                   0.0                 0.875                  0.0              0.979167                  0.0                 0.604167                     0.0                0.679428                    0.0                     1.0                    0.0
       random_budget       0.2      29          1        0.520833            0.0                      0.520833                          0.0            0.354167                0.0            0.125000                0.0               0.000000                   0.0                 0.875                  0.0              1.000000                  0.0                 0.604167                     0.0                0.668041                    0.0                     5.0                    0.0
```

## Paper summary 预览

```text
            selector classifier  fraction  budget  n_repeats  file_acc_mean  file_acc_std  file_macro_f1_mean  file_macro_f1_std  file_balanced_acc_mean  file_balanced_acc_std  file_gmean_mean  file_gmean_std  n_wrong_files_mean  n_wrong_files_std  bsm0_rate_mean  bsm0_rate_std  support0_reachable_rate_mean  support0_reachable_rate_std  support1_rate_mean  support1_rate_std  support2_rate_mean  support2_rate_std  support_ge3_rate_mean  support_ge3_rate_std  lowcov_le1_rate_mean  lowcov_le1_rate_std  lowcov_le2_rate_mean  lowcov_le2_rate_std  mean_support_count_mean  mean_support_count_std  density_risk_a1p0_mean  density_risk_a1p0_std  label_count_range_mean  label_count_range_std                                                                                                                                                                            bsm_note
label_uniform_random   LightGBM       0.2      29          1       0.354167           0.0            0.356815                0.0                0.375000                    0.0         0.321214             0.0                31.0                0.0        0.541667            0.0                      0.541667                          0.0            0.333333                0.0            0.104167                0.0               0.020833                   0.0                 0.875                  0.0              0.979167                  0.0                 0.604167                     0.0                0.679428                    0.0                     1.0                    0.0 lower-is-better: bsm0_rate, support0_reachable_rate, lowcov_le1_rate, lowcov_le2_rate, density_risk_a1p0, label_count_range; higher-is-better: mean_support_count, support_ge3_rate
       random_budget   LightGBM       0.2      29          1       0.520833           0.0            0.508768                0.0                0.517857                    0.0         0.000000             0.0                23.0                0.0        0.520833            0.0                      0.520833                          0.0            0.354167                0.0            0.125000                0.0               0.000000                   0.0                 0.875                  0.0              1.000000                  0.0                 0.604167                     0.0                0.668041                    0.0                     5.0                    0.0 lower-is-better: bsm0_rate, support0_reachable_rate, lowcov_le1_rate, lowcov_le2_rate, density_risk_a1p0, label_count_range; higher-is-better: mean_support_count, support_ge3_rate
```

## 注意

本步骤不使用 test 训练、不使用 test 选择、不使用旧 outputs / experiments 作为正式输入。
