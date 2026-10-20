# V7_02A_mcc5_bsm_error_association_from_03B

## 做什么

本步骤不重新训练模型。它读取已经完成的 03B same-budget selector comparison 输出，将每个 run 的 selected training files 作为 BSM reference，对 val files 重新计算 per-file BSM，并与 file-level predictions 合并。

目标是为 BSM 章节提供独立证据：

```text
BSM0 / lowcov / density-risk 是否与文件级错误结构相关？
这种关联是否在 random / label-uniform / condition-balanced 小文件训练下已经存在？
```

## 输入

```text
source_03B_out_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv
split_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv
```

## 输出

```text
01_file_bsm_prediction_bank.csv
02_bsm_error_by_support_bucket.csv
03_bsm_error_association_summary.csv
04_density_bsm_alpha_family.csv
05_bsm_error_stratified_interaction.csv
06_selector_bsm_profile.csv
run_manifest.json
README.md
output_hashes.csv
```

## 指标方向

```text
wrong_rate：越小越好
bsm0 / lowcov_le1 / lowcov_le2 / density_BSM：风险项，越低越好
same_concept_support / support_ge3：支持厚度，越高越好
AUC_density_predict_wrong：越高说明 density-risk 对错误排序越强
spearman_density_vs_wrong：越正说明 density-risk 越高越容易错
spearman_support_vs_wrong：越负说明 support 越厚越不容易错
```

## 关联摘要预览

```text
                 selector         classifier  fraction  budget  overall_wrong_rate  bsm0_wrong_gap  lowcov_le1_wrong_gap  lowcov_le2_wrong_gap  spearman_density_a1p0_vs_wrong  auc_density_a1p0_predict_wrong
              cbi_lucf_v1           LightGBM       0.2      29            0.447917        0.399652                   NaN                   NaN                        0.397163                        0.697345
              cbi_lucf_v1           LightGBM       0.4      58            0.236458             NaN              0.120290                   NaN                        0.120473                        0.560328
              cbi_lucf_v1           LightGBM       0.6      86            0.173958             NaN             -0.160714              0.036038                       -0.108133                        0.446270
              cbi_lucf_v1 LogisticRegression       0.2      29            0.478125        0.372802                   NaN                   NaN                        0.368819                        0.682439
              cbi_lucf_v1 LogisticRegression       0.4      58            0.254167             NaN              0.132010                   NaN                        0.129027                        0.563055
              cbi_lucf_v1 LogisticRegression       0.6      86            0.221875             NaN             -0.253571              0.061855                       -0.154455                        0.429983
              cbi_lucf_v1            SVM_RBF       0.2      29            0.471875        0.392183                   NaN                   NaN                        0.388236                        0.692164
              cbi_lucf_v1            SVM_RBF       0.4      58            0.271875             NaN              0.160986                   NaN                        0.153976                        0.573636
              cbi_lucf_v1            SVM_RBF       0.6      86            0.203125             NaN              0.044048              0.090918                        0.052821                        0.524729
condition_balanced_random           LightGBM       0.2      29            0.498958        0.484848              0.393391              0.501046                        0.488424                        0.754365
condition_balanced_random           LightGBM       0.4      58            0.342708        0.420488              0.320530              0.292337                        0.401903                        0.731742
condition_balanced_random           LightGBM       0.6      86            0.263542        0.427805              0.274438              0.211855                        0.330748                        0.708360
condition_balanced_random LogisticRegression       0.2      29            0.484375        0.452061              0.401560              0.486402                        0.461962                        0.740702
condition_balanced_random LogisticRegression       0.4      58            0.347917        0.361096              0.230167              0.175479                        0.304204                        0.674784
condition_balanced_random LogisticRegression       0.6      86            0.296875        0.341529              0.182162              0.158002                        0.226231                        0.637424
condition_balanced_random            SVM_RBF       0.2      29            0.500000        0.478754              0.382402              0.251046                        0.480818                        0.750404
condition_balanced_random            SVM_RBF       0.4      58            0.330208        0.416189              0.295092              0.254023                        0.381995                        0.722290
condition_balanced_random            SVM_RBF       0.6      86            0.255208        0.461758              0.249898              0.185172                        0.307092                        0.695487
     label_uniform_random           LightGBM       0.2      29            0.532292        0.462922              0.386401              0.535079                        0.468581                        0.742424
     label_uniform_random           LightGBM       0.4      58            0.314583        0.496586              0.184735              0.251739                        0.331235                        0.688508
     label_uniform_random           LightGBM       0.6      86            0.206250        0.306522              0.139350              0.132202                        0.199123                        0.635250
     label_uniform_random LogisticRegression       0.2      29            0.528125        0.429535              0.396529              0.530890                        0.439842                        0.727441
     label_uniform_random LogisticRegression       0.4      58            0.331250        0.430109              0.185294              0.252588                        0.302906                        0.670073
     label_uniform_random LogisticRegression       0.6      86            0.261458        0.248913              0.106688              0.150635                        0.166450                        0.604100
     label_uniform_random            SVM_RBF       0.2      29            0.530208        0.442062              0.354859              0.331937                        0.445129                        0.730231
     label_uniform_random            SVM_RBF       0.4      58            0.305208        0.437763              0.151798              0.207729                        0.285666                        0.663935
     label_uniform_random            SVM_RBF       0.6      86            0.210417        0.223913              0.158956              0.127466                        0.205202                        0.638356
            random_budget           LightGBM       0.2      29            0.528125        0.502248              0.463452              0.536508                        0.520473                        0.773940
            random_budget           LightGBM       0.4      58            0.350000        0.392509              0.293581              0.279604                        0.376861                        0.718013
            random_budget           LightGBM       0.6      86            0.238542        0.494543              0.248231              0.213527                        0.329904                        0.714502
            random_budget LogisticRegression       0.2      29            0.528125        0.452199              0.418079              0.468783                        0.468674                        0.746677
            random_budget LogisticRegression       0.4      58            0.380208        0.371120              0.220164              0.209311                        0.307124                        0.674571
            random_budget LogisticRegression       0.6      86            0.282292        0.325412              0.140557              0.123137                        0.181855                        0.611957
            random_budget            SVM_RBF       0.2      29            0.515625        0.493125              0.439971              0.523810                        0.507144                        0.766632
            random_budget            SVM_RBF       0.4      58            0.340625        0.410571              0.286255              0.227308                        0.373524                        0.717473
            random_budget            SVM_RBF       0.6      86            0.253125        0.424683              0.212340              0.201079                        0.288992                        0.684181
```

## 当前边界

本步骤是 BSM-error association before CBI / independent BSM evidence。它不证明因果，不使用 test，不进行 selector 选择，不调参。
