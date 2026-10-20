# V5_09D_Paderborn_signal_window_contract_lock

## 做什么
锁定 Paderborn 第二副数据集的正式信号 profile 和 window index。只建立信号/窗口合同，不训练、不提 time-WPT 特征、不建 split。

## 输入
```text
data\kcte_rra_v5\Paderborn\01_metadata\paderborn_metadata_contract.csv
data\kcte_rra_v5\Paderborn\06_locks\paderborn_label_condition_contract_lock.json
```

## 输出
```text
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09D_Paderborn_signal_window_contract_lock
```

## 输出结果
```text
status = REVIEW_REQUIRED
signal_profile = paderborn_hf3_C63_native
window_index_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\03_windows\paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192.csv
n_window_rows = 79485
n_test_rows_used = 0
training_run = False
```

## 注意
这一步只锁信号和窗口。后续 09E 才能从 window_index + raw `.mat` 重新提取 compact time-WPT 特征。
