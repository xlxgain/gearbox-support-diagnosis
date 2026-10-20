# V5-00C MCC5 metadata

## 1. 在做什么

从 V5 RAW manifest 的文件名重建 MCC5 metadata，包括 label、severity、condition_type、speed、load 和 label-speed-load concept。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\00_raw\raw_manifest.csv
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\01_metadata
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\00_data_contract\main\results\V5_00C_metadata
```

## 4. 输出结果

```text
status = PASS
n_files = 240
n_unknown_labels = 0
n_unknown_condition_type = 0
n_unknown_speed = 0
n_unknown_load = 0
n_label_speed_load = 48
n_label_speed_load_severity = 120
```
