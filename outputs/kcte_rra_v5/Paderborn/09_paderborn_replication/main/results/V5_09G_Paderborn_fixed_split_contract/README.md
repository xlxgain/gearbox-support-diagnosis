# V5_09G_Paderborn_fixed_split_contract

## 做什么
为 Paderborn 第二副数据集构造 record-level fixed split。按 bearing_code 分组划分，保证 train_pool / val / test 之间没有 bearing_code 重叠，避免同一实体轴承跨 split 的实例记忆风险。

## 输出
```text
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09G_Paderborn_fixed_split_contract
```

## 输出结果
```text
status = PASS_WITH_REVIEW
ready_for_09H_protocol_input_audit = True
training_run = False
feature_values_used = False
n_test_rows_used_for_model_selection = 0
```

## 注意
本步骤只创建固定 split。small-sample random / label_guarded / AF2-LUCF 选择还没有创建，后续必须只从 train_pool 内部抽取。
