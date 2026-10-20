# V5_09E_Paderborn_C63_native_time_WPT_feature_extraction

## 做什么
从 Paderborn SIGNAL_OK raw `.mat` records 中提取 C63-native compact time-WPT 特征。输入来自 09D2 的 SIGNAL_OK metadata/window index。

## 输入
```text
data\kcte_rra_v5\Paderborn\01_metadata\paderborn_metadata_contract_filtered_signal_ok.csv
data\kcte_rra_v5\Paderborn\03_windows\paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv
data\kcte_rra_v5\Paderborn\06_locks\paderborn_signal_window_contract_lock_SIGNAL_OK.json
```

## 输出
```text
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv
output_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09E_Paderborn_C63_native_time_WPT_feature_extraction
```

## 输出结果
```text
status = PASS
training_run = False
split_created = False
n_test_rows_used = 0
```

## 特征
```text
phase_current_1, phase_current_2, vibration_1
每通道 11 个 time + 14 个 WPT
总特征数 = 63
```
