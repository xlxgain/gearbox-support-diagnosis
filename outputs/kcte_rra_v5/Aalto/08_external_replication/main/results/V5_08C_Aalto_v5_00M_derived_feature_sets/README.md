# V5_08C_Aalto_v5_00M_derived_feature_sets

## 1. 在做什么

从 Aalto formal sensor contract、Aalto formal window_index 和 Aalto RAW CSV 重新提取 v5_00M-derived clean time-WPT 特征，并生成 C75/C63/C54/C39 特征集。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_sensor_contract.json
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\03_window_index\window_index.csv
RAW CSV 路径来自 window_index.source_absolute_path
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Aalto\08_external_replication\main\results\V5_08C_Aalto_v5_00M_derived_feature_sets
```

## 4. 输出结果

```text
status = PASS
main_sensor_group = aalto_acc_top3_trainval_only
main_external_feature_set = C63_no_constant_time
n_file_tasks = 425
n_task_fail = 0
n_feature_sets = 4
n_test_rows_used = 0
main_status = AALTO_V5_00M_DERIVED_FEATURE_SETS_READY
```
