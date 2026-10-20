# V5_09A_Paderborn_contract_audit

## 做什么
Paderborn 第二副数据集 raw inventory / contract audit。只扫描相对路径 `./Paderborn`，解析候选 bearing code 与 N/M/F 工况 token，不训练、不提特征、不做 split。

## 输入
```text
${ORIGINAL_ROOT}\Paderborn
```

## 输出
```text
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09A_Paderborn_contract_audit
```

## 输出结果
```text
status = PASS
ready_for_09B_label_condition_parser_audit = True
n_test_rows_used = 0
training_run = False
```

## 注意
本步骤的 label 只是 preliminary parser，不是正式标签合同。正式标签/condition 必须在 09B 单独锁定。
