# V5_09H_Paderborn_protocol_input_audit_and_budget_scout

## 做什么
审计 Paderborn 协议实验输入，并做 no-training 小样本预算 coverage-risk scout。此步骤不训练，不调参，不使用 test。

## 输入
```text
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\02_splits\paderborn_fixed_split_assignments.csv
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\02_splits\paderborn_window_split_assignments.csv
```

## 输出
```text
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09H_Paderborn_protocol_input_audit_and_budget_scout
${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\06_locks\paderborn_protocol_input_contract_lock.json
```

## 输出结果
```text
status = PASS
selection_pool = train_pool
eval_target = val
test_holdout = unused
recommended_budget = 80
recommended_fraction = 0.05
ready_for_09I_paderborn_protocol_ladder = True
n_test_rows_used = 0
training_run = False
```
