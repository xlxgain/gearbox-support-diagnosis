# V5_08E_Aalto_protocol_input_audit

## 做什么
审计 Aalto 后续 protocol / coverage-aware 外部复现的唯一主输入。

## 允许输入
```text
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_main_external_feature_contract.json
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\C63_no_constant_time.csv
```

## 输出
```text
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_protocol_input_audit_lock.json
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Aalto\08_external_replication\main\results\V5_08E_Aalto_protocol_input_audit\02_aalto_protocol_input_audit_lock.json
```

## 结果
```text
status = PASS
main_status = AALTO_PROTOCOL_INPUT_AUDIT_READY
protocol_input_ready = True
main_external_feature_set = C63_no_constant_time
n_features = 63
n_rows = 117987
n_files = 425
split_counts = {'test': 2880, 'train_pool': 65385, 'val': 49722}
n_deprecated_blocking_artifacts = 0
n_test_rows_used = 0
```
