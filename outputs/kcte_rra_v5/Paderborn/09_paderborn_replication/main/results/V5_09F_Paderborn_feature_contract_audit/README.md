# V5_09F_Paderborn_feature_contract_audit

## 做什么
审计 Paderborn C63-native 特征表是否满足正式合同。只读不改，不训练、不建 split。

## 输入
```text
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\05_feature_sets\F_paderborn_C63_native_feature_names.json
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\01_metadata\paderborn_metadata_contract_filtered_signal_ok.csv
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\03_windows\paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv
```

## 输出
```text
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09F_Paderborn_feature_contract_audit
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\06_locks\paderborn_C63_native_feature_contract_audit_lock.json
```

## 输出结果
```text
status = PASS
n_rows = 79485
n_features = 63
n_records = 2559
n_label_main = 4
n_conditions = 4
n_concept_main_condition = 16
n_nan_total = 0
n_inf_total = 0
ready_for_09G_split_contract = True
n_test_rows_used = 0
training_run = False
```
