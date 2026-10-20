# V5-00B MCC5 RAW manifest

## 1. 在做什么

从 MCC5 原始 CSV 直接重建 V5 RAW manifest，记录每个 RAW CSV 的路径、可读性、列数、大小和 SHA256。

## 2. 输入

```text
输入地址：
${ORIGINAL_ROOT}\MCC5-THU gearbox fault diagnosis datasets
```

## 3. 输出

```text
输出地址：
${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\00_raw
${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\00_data_contract\main\results\V5_00B_raw_manifest
```

## 4. 输出结果

```text
status = PASS
n_csv = 240
n_readable_csv = 240
n_unreadable_csv = 0
n_unique_sha256 = 240
n_duplicate_sha256 = 0
n_expected_main_columns_ok = 239
```
