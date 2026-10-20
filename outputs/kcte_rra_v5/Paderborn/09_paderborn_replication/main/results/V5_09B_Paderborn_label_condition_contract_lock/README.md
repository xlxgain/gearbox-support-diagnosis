# V5_09B_Paderborn_label_condition_contract_lock

## 做什么
锁定 Paderborn 第二副数据集的 label / condition 合同。只使用 09A inventory，不训练、不提特征、不建 split。

## 输入
```text
09A inventory
```

## 输出
```text
metadata_contract = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\01_metadata\paderborn_metadata_contract.csv
lock_json = ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\06_locks\paderborn_label_condition_contract_lock.json
output_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09B_Paderborn_label_condition_contract_lock
```

## 输出结果
```text
status = PASS
ready_for_09C_signal_column_audit = True
recommended_main_label_column = label_family4
recommended_main_condition_column = condition_id
recommended_main_concept_column = concept_main_condition
n_test_rows_used = 0
training_run = False
```

## 注意
主任务暂定为 label_family4，不把 label_code32 作为主任务，避免把第二副数据集变成具体 bearing instance 识别。
