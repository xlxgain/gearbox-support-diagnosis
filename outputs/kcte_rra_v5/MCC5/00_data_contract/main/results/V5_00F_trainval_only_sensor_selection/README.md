# V5-00F train/val-only sensor selection

## 1. 在做什么

在完全不读取 test split 的前提下，基于 V5 RAW CSV 和 V5 window_index 对六个振动传感器做 train/val-only 传感器审计，并锁定 strict core sensors 与 formal top-3 sensors。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\03_windows\window_index.csv
RAW CSV 路径来自 window_index.source_absolute_path
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\sensor_selection_trainval_only
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\00_data_contract\main\results\V5_00F_trainval_only_sensor_selection
```

## 4. 输出结果

```text
status = PASS
n_train_windows = 6768
n_val_windows = 2256
n_test_windows_used = 0
strict_core_sensors = ['gearbox_vibration_y', 'gearbox_vibration_x']
formal_top3_sensors = ['gearbox_vibration_y', 'gearbox_vibration_x', 'gearbox_vibration_z']
formal_matches_gearbox_xyz = True
```
