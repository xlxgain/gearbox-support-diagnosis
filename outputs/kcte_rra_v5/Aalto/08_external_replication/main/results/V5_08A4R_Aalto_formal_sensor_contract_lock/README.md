# V5_08A4R_Aalto_formal_sensor_contract_lock

## 做什么
锁定 Aalto 正式传感器合同，替换前面错误的可用性-only acc1-acc4 传感器锁。

## 输入
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\sensor_selection_trainval_only\aalto_sensor_selection_trainval_only_lock.json`

## 输出
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_sensor_contract.json`
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_formal_sensor_contract_lock.json`
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_sensor_whitelist_lock.json`
- `${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Aalto\08_external_replication\main\results\V5_08A4R_Aalto_formal_sensor_contract_lock`

## 结果
- status = `PASS`
- main_status = `AALTO_FORMAL_SENSOR_CONTRACT_LOCK_READY`
- main_sensors = `['acc3', 'acc4', 'acc1']`
- strict_core_sensors = `['acc3', 'acc1']`
- n_test_rows_used = `0`

## 边界
这一步只锁正式传感器，不提正式特征、不训练、不生成 split。后续 Aalto 正式特征必须从 raw CSV 重新提取。
