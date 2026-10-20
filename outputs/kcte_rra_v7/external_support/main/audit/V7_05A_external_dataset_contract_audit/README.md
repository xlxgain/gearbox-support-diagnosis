# V7_05A external dataset contract audit summary

| dataset   | status   | feature_status    | file_col      | label_col     | split_col       | condition_cols                              |   n_rows |   n_files |   train_pool_files |   val_files |   feature_cols_count | feature_csv                                                                                                        | split_source   | split_merge_key   |
|:----------|:---------|:------------------|:--------------|:--------------|:----------------|:--------------------------------------------|---------:|----------:|-------------------:|------------:|---------------------:|:-------------------------------------------------------------------------------------------------------------------|:---------------|:------------------|
| Aalto     | PASS     | PASS_CANONICAL_63 | relative_path | label_detail  | effective_split | speed_condition|load_condition|condition_id |   117987 |       425 |                250 |         157 |                   63 | ${ORIGINAL_ROOT}\data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\C63_no_constant_time.csv | feature_table  | nan               |
| Paderborn | PASS     | PASS_CANONICAL_63 | record_id     | label_family4 | effective_split | condition_id                                |    79485 |      2559 |               1600 |         480 |                   63 | ${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv | split_csv      | record_id         |

## Decision rule

- Only datasets with `status=PASS` and stable file_col should be used for external CBI/BSM validation.
- If a previous script used an unstable file_col, do not continue training; patch the dataset spec first.
