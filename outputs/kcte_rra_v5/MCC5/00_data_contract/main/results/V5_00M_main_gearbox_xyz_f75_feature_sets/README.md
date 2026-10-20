# V5-00M main gearbox_xyz F75 feature sets

## 1. 在做什么

从 V5 main sensor contract、V5 window_index 和 RAW CSV 重新提取 gearbox_xyz 主线 F75 clean time-WPT 特征，并生成 V4-compatible C75/C63/C54/C39 主线特征集。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_sensor_contract.json
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\03_windows\window_index.csv
RAW CSV 路径来自 window_index.source_absolute_path
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\00_data_contract\main\results\V5_00M_main_gearbox_xyz_f75_feature_sets
```

## 4. 输出结果

```text
status = PASS
main_sensor_group = gearbox_xyz
n_file_tasks = 240
n_task_fail = 0
n_feature_sets = 4
main_status = MAIN_GEARBOX_XYZ_FEATURE_SETS_READY
```
