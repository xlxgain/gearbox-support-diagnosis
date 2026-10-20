# V5_08A3R_Aalto_trainval_only_sensor_reselection

## 做什么
按 MCC5 V5-00F 的 train/val-only 传感器筛选逻辑，重新对 Aalto dataset-native accelerometer 传感器做正式重选。

## 输入
- raw_dir: `${ORIGINAL_ROOT}\Aalto Gear Failure Dataset 3012Hz`
- raw CSV only

## 方法边界
- 只使用 train_pool + val。
- test 文件/窗口保留但不进入 sensor scoring。
- sensor score = train-only discriminability + train-only LightGBM contribution + train-only bootstrap stability。
- validation 只作为 sanity / human review，不自动替代 train-only top-k。
- 不提取正式 time-WPT 特征，不训练论文结果模型。

## 输出
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\sensor_selection_trainval_only\aalto_sensor_selection_trainval_only_lock.json`
- `${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Aalto\08_external_replication\main\tables\V5_08A3R_Aalto_trainval_only_sensor_reselection\05_sensor_selection_scores_trainval_only.csv`
- `${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Aalto\08_external_replication\main\tables\V5_08A3R_Aalto_trainval_only_sensor_reselection\07_sensor_group_val_sanity_metrics.csv`

## 结果
- status = `PASS`
- candidate_sensor_columns = `['acc1', 'acc2', 'acc3', 'acc4']`
- formal_topk_sensors = `['acc3', 'acc4', 'acc1']`
- strict_core_sensors = `['acc3', 'acc1']`
- all_dataset_native_accelerometers = `['acc1', 'acc2', 'acc3', 'acc4']`
- human_review_required = `False`
- n_test_rows_used = `0`
