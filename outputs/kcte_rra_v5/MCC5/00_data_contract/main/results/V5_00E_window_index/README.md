# V5-00E MCC5 window index

## 1. 在做什么

按文件级 split 之后生成 MCC5 正式窗口索引。窗口只作为文件内证据，不进行窗口随机泄漏划分。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\00_raw\raw_manifest.csv
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\01_metadata\metadata.csv
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\03_windows
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\00_data_contract\main\results\V5_00E_window_index
```

## 4. 输出结果

```text
status = PASS
window_size = 8192
step_size = 16384
drop_last = True
n_files = 240
n_windows = 11280
per_file_windows_min = 47
per_file_windows_mean = 47.0
per_file_windows_max = 47
n_file_audit_fail = 0
```
