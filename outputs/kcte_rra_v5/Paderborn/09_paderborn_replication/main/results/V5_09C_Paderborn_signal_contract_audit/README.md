# V5_09C_Paderborn_signal_contract_audit

## 做什么
审计 Paderborn `.mat` 文件内部信号结构，找出稳定 numeric signal paths。只审计，不训练、不提最终特征、不建 split。

## 输出
```text
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\Paderborn\09_paderborn_replication\main\results\V5_09C_Paderborn_signal_contract_audit
```

## 输出结果
```text
status = PASS_WITH_REVIEW
ready_for_09D_window_feature_contract = True
recommended_signal_paths = ['N15_M07_F04_KI16_1.X[1].Data', 'N15_M07_F04_KI16_1.Y[1].Data', 'N15_M07_F04_KI16_1.Y[2].Data']
n_test_rows_used = 0
training_run = False
```

## 注意
recommended_signal_paths 是信号候选合同，需要人工看一眼变量名是否符合 Paderborn 官方语义。09D 才会正式做窗口/特征合同。
