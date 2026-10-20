# Paderborn external dataset contract audit

status = `PASS`
feature_status = `PASS_CANONICAL_63`

## Selected input

- feature_csv: `${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv`
- feature_csv_sha256: `f80562fe8ee14a10b03727df94e2f0ffb6acf906b8e6000b1864533f09e3d31f`
- split_csv: `${ORIGINAL_ROOT}\data\kcte_rra_v5\Paderborn\02_splits\paderborn_fixed_split_assignments.csv`
- split_source: `split_csv`
- split_merge_key: `record_id`

## Recommended config

- file_col: `record_id`
- label_col: `label_family4`
- split_col: `effective_split`
- condition_cols: `['condition_id']`
- feature_cols_count: `63`

## Split profile

| split      |   n_rows |   n_files |   n_labels |   n_condition_id |   n_label_condition_concepts |
|:-----------|---------:|----------:|-----------:|-----------------:|-----------------------------:|
| test       |    14888 |       479 |          4 |                4 |                           16 |
| train_pool |    49676 |      1600 |          4 |                4 |                           16 |
| val        |    14921 |       480 |          4 |                4 |                           16 |

## Candidate file-column stability top 10

| file_col                             |   n_rows |   n_file_groups |   unique_ratio |   median_rows_per_file |   max_rows_per_file | stable   | unstable_cols                              | max_nunique_by_stable_col                                     | bad_group_examples                                                                                                                          | known_bad_name   | split_values_seen   |   score |
|:-------------------------------------|---------:|----------------:|---------------:|-----------------------:|--------------------:|:---------|:-------------------------------------------|:--------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------|:-----------------|:--------------------|--------:|
| record_id                            |    79485 |            2559 |    0.0321948   |                   31   |                  36 | True     |                                            | {"label_family4": 1, "effective_split": 1, "condition_id": 1} |                                                                                                                                             | False            | test,train_pool,val |  1275.9 |
| relative_path                        |    79485 |            2559 |    0.0321948   |                   31   |                  36 | True     |                                            | {"label_family4": 1, "effective_split": 1, "condition_id": 1} |                                                                                                                                             | False            | test,train_pool,val |  1275.9 |
| file_key                             |    79485 |            2559 |    0.0321948   |                   31   |                  36 | True     |                                            | {"label_family4": 1, "effective_split": 1, "condition_id": 1} |                                                                                                                                             | False            | test,train_pool,val |  1275.9 |
| signal_length                        |    79485 |             394 |    0.00495691  |                   31   |               32302 | False    | label_family4,effective_split,condition_id | {"label_family4": 4, "effective_split": 3, "condition_id": 4} | 255996;255997;255998;255999;256000;256001;256002;256003;256004;256005;256006;256007;256008;256009;256010;256013;256018;256070;256072;256073 | False            | test,train_pool,val |   -40.6 |
| window_id_in_record                  |    79485 |              36 |    0.000452916 |                 2559   |                2559 | False    | label_family4,effective_split,condition_id | {"label_family4": 4, "effective_split": 3, "condition_id": 4} | 0;1;2;3;4;5;6;7;8;9;10;11;12;13;14;15;16;17;18;19                                                                                           | False            | test,train_pool,val |   -96.4 |
| window_start                         |    79485 |              36 |    0.000452916 |                 2559   |                2559 | False    | label_family4,effective_split,condition_id | {"label_family4": 4, "effective_split": 3, "condition_id": 4} | 0;8192;16384;24576;32768;40960;49152;57344;65536;73728;81920;90112;98304;106496;114688;122880;131072;139264;147456;155648                   | False            | test,train_pool,val |   -96.4 |
| window_end                           |    79485 |              36 |    0.000452916 |                 2559   |                2559 | False    | label_family4,effective_split,condition_id | {"label_family4": 4, "effective_split": 3, "condition_id": 4} | 8192;16384;24576;32768;40960;49152;57344;65536;73728;81920;90112;98304;106496;114688;122880;131072;139264;147456;155648;163840              | False            | test,train_pool,val |   -96.4 |
| bearing_code                         |    79485 |              32 |    0.000402592 |                 2483.5 |                2500 | False    | condition_id                               | {"label_family4": 1, "effective_split": 1, "condition_id": 4} | K001;K002;K003;K004;K005;K006;KA01;KA03;KA04;KA05;KA06;KA07;KA08;KA09;KA15;KA16;KA22;KA30;KB23;KB24                                         | False            | test,train_pool,val |   -96.8 |
| vibration_1__wpt__wpt_max_band_index |    79485 |               8 |    0.000100648 |                  104   |               43528 | False    | label_family4,effective_split,condition_id | {"label_family4": 4, "effective_split": 3, "condition_id": 4} | 0.0;1.0;2.0;3.0;4.0;5.0;6.0;7.0                                                                                                             | False            | test,train_pool,val |   -99.2 |
| N_token                              |    79485 |               2 |    2.5162e-05  |                39742.5 |               59615 | False    | label_family4,effective_split,condition_id | {"label_family4": 4, "effective_split": 3, "condition_id": 3} | N09;N15                                                                                                                                     | False            | test,train_pool,val |   -99.8 |
