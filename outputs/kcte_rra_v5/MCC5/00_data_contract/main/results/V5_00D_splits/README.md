# V5-00D MCC5 splits

## 1. 在做什么

从 V5 metadata 重建固定 file-level split 和 small-sample random / coverage-aware split。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\01_metadata\metadata.csv
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\00_data_contract\main\results\V5_00D_splits
```

## 4. 输出结果

```text
status = PASS
fixed_train_pool = 144
fixed_val = 48
fixed_test = 48
n_repeats = 30
fractions = [0.2, 0.4]
protocols = ['random', 'coverage_aware']
n_small_sample_rows = 28800
n_coverage_audit_rows = 120
```
