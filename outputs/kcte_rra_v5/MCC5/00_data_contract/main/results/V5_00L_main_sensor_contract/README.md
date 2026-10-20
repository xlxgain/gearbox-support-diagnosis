# V5-00L main sensor contract

## 1. 在做什么

从 train/val-only 传感器筛选结果出发，锁定下一阶段主线传感器为 gearbox_xyz。F50/F75 对比结果全部保留在 experiments，不进入主结果。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\sensor_selection_trainval_only\sensor_selection_trainval_only_lock.json
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_sensor_contract.json
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\00_data_contract\main\results\V5_00L_main_sensor_contract
```

## 4. 输出结果

```text
status = PASS
main_sensor_group = gearbox_xyz
main_sensors = ['gearbox_vibration_x', 'gearbox_vibration_y', 'gearbox_vibration_z']
strict_core_sensors_recorded_as_branch = ['gearbox_vibration_y', 'gearbox_vibration_x']
```
