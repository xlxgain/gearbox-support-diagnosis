# V5_08B_Aalto_formal_metadata_split_window_index

## 做什么
生成 Aalto 正式 raw manifest、metadata、ordinary file-level fixed split 和 formal window index。

## 输入
- raw_dir = `${ORIGINAL_ROOT}\Aalto Gear Failure Dataset 3012Hz`
- formal sensor lock = `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_formal_sensor_contract_lock.json`
- formal window lock = `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_formal_window_contract_lock.json`

## 输出
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\00_raw_manifest\raw_manifest.csv`
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\01_metadata\metadata.csv`
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\02_splits\fixed_split_assignments.csv`
- `${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\03_window_index\window_index.csv`

## 结果
- status = `PASS`
- main_status = `AALTO_FORMAL_METADATA_SPLIT_WINDOW_INDEX_READY`
- n_files = `425`
- n_label_detail = `9`
- n_conditions = `18`
- n_concepts_detail = `162`
- n_windows = `117987`
- n_test_rows_used = `0`

## 边界
这一步只建正式索引，不提特征、不训练。window-random 后续是 common-practice baseline；ordinary file-level 必须按 raw file 隔离。
