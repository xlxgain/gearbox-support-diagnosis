# V5_08A5R_Aalto_formal_window_contract_lock

## 做什么
锁定 Aalto 正式 window construction contract。只锁窗口构造，不建 metadata/split/window_index，不提特征，不训练。

## 输入
- raw_dir = `${ORIGINAL_ROOT}\Aalto Gear Failure Dataset 3012Hz`
- sensor contract = `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_sensor_contract.json`

## 输出
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_formal_window_contract_lock.json`
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_window_contract_lock.json`
- `01_formal_window_file_audit.csv`
- `01_window_candidate_audit.csv`

## 结果
- status = `PASS`
- main_status = `AALTO_FORMAL_WINDOW_CONTRACT_LOCK_READY`
- main_sensors = `['acc3', 'acc4', 'acc1']`
- window_size = `4096`
- step_size = `2048`
- overlap_ratio = `0.5`
- total_windows_under_contract = `117987`
- n_test_rows_used = `0`

## 边界
window-random 后续按 window-level random split 作为常见宽松对照；ordinary file-level 后续必须 raw-file isolated。
