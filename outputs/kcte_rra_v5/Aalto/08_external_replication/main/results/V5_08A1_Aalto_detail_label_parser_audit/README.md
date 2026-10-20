# V5_08A1_Aalto_detail_label_parser_audit

## 做什么
修正 Aalto 详细标签解析审计：`label_detail = healthy` 或 `fault_mode + severity`。

## 输入
`${ORIGINAL_ROOT}\Aalto Gear Failure Dataset 3012Hz`

## 输出
- `01_aalto_detail_label_parse_by_file.csv`
- `01_aalto_detail_label_parse_summary.csv`
- `02_aalto_detail_label_parse_distributions.csv`
- `03_aalto_detail_label_parse_decision.json`

## 结果
- status = `PASS`
- main_status = `AALTO_DETAIL_LABEL_PARSE_AUDIT_READY`
- n_label_detail = `9`
- n_conditions = `18`
- n_test_rows_used = `0`
