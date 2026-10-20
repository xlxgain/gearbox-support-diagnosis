# V7 MCC5 CBI-LUCF three classifiers × three budgets

## 做什么

使用 V7 common 函数重跑 MCC5：CBI-LUCF selected files，在 20% / 40% / 60% 训练文件预算下训练三个传统分类器，并统一输出 file-level metrics。

## 分类器

```text
LightGBM
SVM_RBF
LogisticRegression
```

## 四个核心评价分

```text
file_acc
file_macro_f1
file_balanced_acc
file_gmean
```

同时保留 `n_wrong_files`，越小越好。

## 预算比例

```text
0.2, 0.4, 0.6
```

预算按 train_pool 文件数计算：`budget = round(fraction × n_train_pool_files)`。

## 输入

```text
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv
split_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv
```

## 输出

```text
out_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03A_mcc5_cbi_lucf_3clf_3budget
```

## 结果摘要

| selector    | classifier         |   fraction |   budget |   n_repeats |   file_acc_mean |   file_acc_std |   file_macro_f1_mean |   file_macro_f1_std |   file_balanced_acc_mean |   file_balanced_acc_std |   file_gmean_mean |   file_gmean_std |   n_wrong_files_mean |   n_wrong_files_std |
|:------------|:-------------------|-----------:|---------:|------------:|----------------:|---------------:|---------------------:|--------------------:|-------------------------:|------------------------:|------------------:|-----------------:|---------------------:|--------------------:|
| cbi_lucf_v1 | LightGBM           |        0.2 |       29 |          20 |        0.552083 |      0.0460918 |             0.553745 |           0.0487312 |                 0.58631  |               0.0367691 |          0.470635 |        0.17025   |                21.5  |             2.21241 |
| cbi_lucf_v1 | LightGBM           |        0.4 |       58 |          20 |        0.763542 |      0.0371911 |             0.766243 |           0.0356802 |                 0.796131 |               0.031371  |          0.757566 |        0.0440348 |                11.35 |             1.78517 |
| cbi_lucf_v1 | LightGBM           |        0.6 |       86 |          20 |        0.826042 |      0.0541899 |             0.839354 |           0.0527402 |                 0.846131 |               0.0500356 |          0.823295 |        0.0606869 |                 8.35 |             2.60111 |
| cbi_lucf_v1 | LogisticRegression |        0.2 |       29 |          20 |        0.523958 |      0.0656289 |             0.528094 |           0.0560732 |                 0.55625  |               0.0589089 |          0.463292 |        0.126405  |                22.85 |             3.15019 |
| cbi_lucf_v1 | LogisticRegression |        0.4 |       58 |          20 |        0.744792 |      0.0437396 |             0.746473 |           0.0410149 |                 0.78006  |               0.0377192 |          0.734389 |        0.0465521 |                12.25 |             2.0995  |
| cbi_lucf_v1 | LogisticRegression |        0.6 |       86 |          20 |        0.777083 |      0.0271213 |             0.781396 |           0.030005  |                 0.808929 |               0.0232468 |          0.768493 |        0.0341854 |                10.7  |             1.30182 |
| cbi_lucf_v1 | SVM_RBF            |        0.2 |       29 |          20 |        0.528125 |      0.0578595 |             0.5294   |           0.0609154 |                 0.565774 |               0.0619937 |          0.402417 |        0.212798  |                22.65 |             2.77726 |
| cbi_lucf_v1 | SVM_RBF            |        0.4 |       58 |          20 |        0.728125 |      0.0494279 |             0.726237 |           0.0526944 |                 0.745536 |               0.0506873 |          0.710305 |        0.0576132 |                13.05 |             2.37254 |
| cbi_lucf_v1 | SVM_RBF            |        0.6 |       86 |          20 |        0.796875 |      0.0415981 |             0.79157  |           0.0463275 |                 0.791369 |               0.0412156 |          0.762386 |        0.0535984 |                 9.75 |             1.99671 |

## 注意

本步骤不使用 test 训练、不使用 test 选择、不使用旧 outputs / experiments 作为正式输入。
