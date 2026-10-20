# V7_02C_mcc5_bsm_orthogonal_interaction_from_02A

## 做什么

本步骤不重新训练诊断模型。它读取 02A 的 file-level BSM × prediction bank，进行分层相互分析和正交调整分析。

核心问题：

```text
1. BSM-error association 是否在控制 label / speed / load / selector / classifier / budget 后仍然提供增量信息？
2. speed 是否是 MCC5 中比 load 更关键的 condition fracture axis？
3. 哪些 label-speed-load 组合构成 residual high-risk hotspots？
```

## 输入

```text
source_02A_file_bank = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02A_mcc5_bsm_error_association_from_03B\01_file_bsm_prediction_bank.csv
```

## 输出

```text
01_stratified_support_gradient.csv
02_axis_conditioned_association.csv
03_residual_hotspots.csv
04_wrong_risk_cv_fold_metrics.csv
05_wrong_risk_cv_summary.csv
06_wrong_risk_cv_predictions.csv
07_selector_budget_adjusted_association.csv
run_manifest.json
README.md
output_hashes.csv
```

## 判断标准

```text
controls_plus_bsm 的 AUC / AP 高于 controls_only，且 log-loss 更低：
  说明 BSM 在 label/speed/load/classifier/budget 控制后仍有增量解释力。

support_bucket 梯度在 baseline selectors 的多个 strata 中保持：
  说明 BSM 不是单一标签或单一工况驱动的偶然现象。

residual hotspots：
  用于后续 Failure Anatomy 章节解释 CBI 后剩余错误。
```

## CV summary preview

```text
                  scope        model_name  n_folds  auc_mean  auc_std  average_precision_mean  average_precision_std  log_loss_mean  log_loss_std  delta_auc_vs_controls_mean  delta_auc_vs_controls_std  delta_ap_vs_controls_mean  delta_ap_vs_controls_std  delta_logloss_vs_controls_mean  delta_logloss_vs_controls_std
          all_selectors          bsm_only        5  0.722215 0.036757                0.560000               0.079277       0.598209      0.032142                    0.010576                   0.037506                   0.009794                  0.044676                       -0.026787                       0.025872
          all_selectors     controls_only        5  0.711639 0.047555                0.550206               0.099205       0.624995      0.037706                    0.000000                   0.000000                   0.000000                  0.000000                        0.000000                       0.000000
          all_selectors controls_plus_bsm        5  0.790219 0.055981                0.684634               0.096767       0.552526      0.059585                    0.078580                   0.016680                   0.134428                  0.034256                       -0.072469                       0.029918
baseline_selectors_only          bsm_only        5  0.737147 0.038566                0.585777               0.082168       0.589690      0.034022                    0.030904                   0.031346                   0.028206                  0.039184                       -0.040117                       0.028416
baseline_selectors_only     controls_only        5  0.706243 0.040701                0.557571               0.091576       0.629807      0.030305                    0.000000                   0.000000                   0.000000                  0.000000                        0.000000                       0.000000
baseline_selectors_only controls_plus_bsm        5  0.796096 0.048792                0.700337               0.089679       0.548251      0.052955                    0.089853                   0.014453                   0.142766                  0.032919                       -0.081556                       0.030721
```

## Residual hotspot preview

```text
                 selector         classifier  fraction  budget                  label_8class speed_condition load_condition support_bucket  n_rows  wrong_rate  density_a1p0_mean  residual_hotspot_score
     label_uniform_random LogisticRegression       0.2      29                     gear_wear         3000rpm           20Nm       support0      28    1.000000           1.000000                3.367296
              cbi_lucf_v1 LogisticRegression       0.6      86                     gear_wear         3000rpm           20Nm       support2      40    0.900000           0.135335                3.342215
              cbi_lucf_v1           LightGBM       0.2      29                     gear_wear         3000rpm           20Nm       support0      26    1.000000           1.000000                3.295837
              cbi_lucf_v1 LogisticRegression       0.2      29                     gear_wear         3000rpm           20Nm       support0      26    1.000000           1.000000                3.295837
              cbi_lucf_v1            SVM_RBF       0.2      29                     gear_wear         3000rpm           20Nm       support0      26    1.000000           1.000000                3.295837
              cbi_lucf_v1           LightGBM       0.4      58                   teeth_crack         3000rpm           20Nm       support1      28    0.964286           0.367879                3.247035
     label_uniform_random           LightGBM       0.2      29                     gear_wear         3000rpm           20Nm       support0      28    0.964286           1.000000                3.247035
     label_uniform_random            SVM_RBF       0.2      29                     gear_wear         3000rpm           20Nm       support0      28    0.964286           1.000000                3.247035
              cbi_lucf_v1 LogisticRegression       0.4      58                     gear_wear         3000rpm           20Nm       support1      34    0.911765           0.367879                3.241641
              cbi_lucf_v1           LightGBM       0.6      86                   teeth_crack         3000rpm           20Nm       support2      38    0.868421           0.135335                3.181514
     label_uniform_random           LightGBM       0.2      29                   teeth_crack         3000rpm           20Nm       support0      26    0.961538           1.000000                3.169074
            random_budget            SVM_RBF       0.2      29                   teeth_crack         3000rpm           20Nm       support0      22    1.000000           1.000000                3.135494
              cbi_lucf_v1            SVM_RBF       0.4      58                   teeth_crack         3000rpm           20Nm       support1      28    0.928571           0.367879                3.126775
              cbi_lucf_v1            SVM_RBF       0.6      86                        health         3000rpm           20Nm       support1      20    1.000000           0.367879                3.044522
condition_balanced_random           LightGBM       0.2      29                     gear_wear         3000rpm           20Nm       support0      20    1.000000           1.000000                3.044522
condition_balanced_random LogisticRegression       0.2      29                     gear_wear         3000rpm           20Nm       support0      20    1.000000           1.000000                3.044522
condition_balanced_random            SVM_RBF       0.2      29                     gear_wear         3000rpm           20Nm       support0      20    1.000000           1.000000                3.044522
            random_budget           LightGBM       0.4      58                     gear_wear         3000rpm           20Nm       support0      20    1.000000           1.000000                3.044522
            random_budget LogisticRegression       0.4      58                     gear_wear         3000rpm           20Nm       support0      20    1.000000           1.000000                3.044522
     label_uniform_random LogisticRegression       0.2      29                   teeth_crack         3000rpm           20Nm       support0      26    0.923077           1.000000                3.042311
     label_uniform_random            SVM_RBF       0.2      29                   teeth_crack         3000rpm           20Nm       support0      26    0.923077           1.000000                3.042311
              cbi_lucf_v1 LogisticRegression       0.6      86 teeth_break_and_bearing_inner         1000rpm           20Nm       support2      19    1.000000           0.135335                2.995732
              cbi_lucf_v1            SVM_RBF       0.6      86 teeth_break_and_bearing_inner         1000rpm           20Nm       support2      19    1.000000           0.135335                2.995732
condition_balanced_random           LightGBM       0.2      29                        health         2000rpm           10Nm       support0      19    1.000000           1.000000                2.995732
condition_balanced_random LogisticRegression       0.2      29                        health         2000rpm           10Nm       support0      19    1.000000           1.000000                2.995732
condition_balanced_random            SVM_RBF       0.2      29                        health         2000rpm           10Nm       support0      19    1.000000           1.000000                2.995732
              cbi_lucf_v1           LightGBM       0.2      29                   teeth_crack         3000rpm           20Nm       support0      22    0.954545           1.000000                2.992972
              cbi_lucf_v1            SVM_RBF       0.2      29                   teeth_crack         3000rpm           20Nm       support0      22    0.954545           1.000000                2.992972
condition_balanced_random           LightGBM       0.4      58                   teeth_crack         3000rpm           20Nm       support1      22    0.954545           0.367879                2.992972
condition_balanced_random            SVM_RBF       0.4      58                   teeth_crack         3000rpm           20Nm       support1      22    0.954545           0.367879                2.992972
     label_uniform_random           LightGBM       0.4      58                   teeth_crack         3000rpm           20Nm       support1      22    0.954545           0.367879                2.992972
            random_budget           LightGBM       0.2      29                   teeth_crack         3000rpm           20Nm       support0      22    0.954545           1.000000                2.992972
     label_uniform_random           LightGBM       0.2      29 teeth_break_and_bearing_outer         3000rpm           20Nm       support0      30    0.866667           1.000000                2.976122
     label_uniform_random LogisticRegression       0.2      29 teeth_break_and_bearing_outer         3000rpm           20Nm       support0      30    0.866667           1.000000                2.976122
     label_uniform_random            SVM_RBF       0.2      29 teeth_break_and_bearing_outer         3000rpm           20Nm       support0      30    0.866667           1.000000                2.976122
              cbi_lucf_v1 LogisticRegression       0.6      86                     gear_wear         2000rpm           20Nm       support2      18    1.000000           0.135335                2.944439
condition_balanced_random           LightGBM       0.2      29 teeth_break_and_bearing_inner         2000rpm           20Nm       support0      18    1.000000           1.000000                2.944439
            random_budget           LightGBM       0.2      29                        health         2000rpm           10Nm       support0      18    1.000000           1.000000                2.944439
            random_budget LogisticRegression       0.2      29                        health         2000rpm           10Nm       support0      18    1.000000           1.000000                2.944439
            random_budget            SVM_RBF       0.2      29                        health         2000rpm           10Nm       support0      18    1.000000           1.000000                2.944439
```
