# V5_08A0_Aalto_dataset_reading_note_and_raw_inventory

## 做什么
Aalto 外部复现重新开始后的 raw inventory / 数据集解读入口。只做读取审计，不做训练、不提特征、不建 split、不锁传感器。

## 输入
- raw_dir = `${ORIGINAL_ROOT}\Aalto Gear Failure Dataset 3012Hz`

## 输出
- `01_raw_file_inventory.csv`
- `02_column_inventory_by_file.csv`
- `01_aalto_raw_inventory_summary.csv`
- `02_aalto_parsed_field_distributions.csv`
- `03_aalto_column_summary.csv`
- `04_aalto_candidate_signal_columns.csv`
- `03_framework_boundary_and_dataset_reading_note.md`
- `04_aalto_restart_raw_inventory_decision.json`
- `run_manifest.json`

## 结果
- status = `PASS`
- main_status = `AALTO_RESTART_RAW_INVENTORY_READY`
- n_csv_files = `425`
- n_readable_csv = `425`
- n_test_rows_used = `0`
