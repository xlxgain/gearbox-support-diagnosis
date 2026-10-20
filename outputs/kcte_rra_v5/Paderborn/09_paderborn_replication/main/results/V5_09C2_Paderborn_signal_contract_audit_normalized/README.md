# V5_09C2_Paderborn_signal_contract_audit_normalized

## 做什么
修正 09C 的路径归一化问题：去掉 `.mat` 文件名对应的顶层变量，把 `N15_...Y[1].Data` 归一化为 `Y[1].Data`，并尝试读取 channel Name/Unit。只审计，不训练、不提特征、不建 split。

## 输出
```text
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09C2_Paderborn_signal_contract_audit_normalized
```

## 输出结果
```text
status = PASS_WITH_REVIEW
ready_for_09D_window_feature_contract = True
recommended_signal_paths = ['Y[6].Data']
n_test_rows_used = 0
training_run = False
```

## 注意
09D 只能使用这里稳定出现的 normalized_signal_paths；不要使用 09C 里带具体文件名的路径。
