# V5_09D2_Paderborn_bad_record_exception_lock

## 做什么
对 09D 发现的坏记录进行显式例外锁定。只排除 signal audit 失败的 raw record，不训练、不提特征、不建 split。

## 输入
```text
09D signal_channel_audit_by_record
09D window_index_copy
09B metadata contract
```

## 输出
```text
metadata_filtered_signal_ok = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\01_metadata\paderborn_metadata_contract_filtered_signal_ok.csv
window_index_signal_ok = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\03_windows\paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv
exception_lock = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\06_locks\paderborn_bad_record_exception_lock.json
signal_window_lock_signal_ok = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\06_locks\paderborn_signal_window_contract_lock_SIGNAL_OK.json
```

## 输出结果
```text
status = PASS_WITH_REVIEW
n_records_before = 2560
n_records_signal_ok = 2559
n_records_excluded = 1
bad_record_rate = 0.00039063
ready_for_09E_feature_extraction = True
n_test_rows_used = 0
training_run = False
```

## 注意
被排除记录已经在 `01_bad_record_exception_audit.csv` 和 lock JSON 中明示。后续 09E 必须使用 SIGNAL_OK metadata/window_index，不得使用原始 2560 全量 metadata 直接提特征。
