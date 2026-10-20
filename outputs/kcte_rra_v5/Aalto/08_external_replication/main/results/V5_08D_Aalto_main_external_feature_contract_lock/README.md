# V5_08D_Aalto_main_external_feature_contract_lock

## 做什么
锁定 Aalto 后续外部复现主特征入口。

## 输入
```text
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\C63_no_constant_time.csv
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\C63_no_constant_time_feature_names.json
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\Aalto_v5_00M_derived_feature_set_registry.json
```

## 输出
```text
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_main_external_feature_contract.json
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\06_locks\aalto_feature_input_contract.json
${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\Aalto_main_external_feature_contract.json
```

## 结果
```text
status = PASS
main_status = AALTO_MAIN_EXTERNAL_FEATURE_CONTRACT_READY
main_external_feature_set = C63_no_constant_time
n_features = 63
n_rows = 117987
n_files = 425
split_counts = {'test': 2880, 'train_pool': 65385, 'val': 49722}
n_test_rows_used = 0
feature_set_selection_done = False
training_for_feature_selection_done = False
training_for_paper_result_done = False
```

## 注意
C63_no_constant_time 是按 MCC5 主线策略对齐锁定，不是由 Aalto validation 或 test 表现选择。
