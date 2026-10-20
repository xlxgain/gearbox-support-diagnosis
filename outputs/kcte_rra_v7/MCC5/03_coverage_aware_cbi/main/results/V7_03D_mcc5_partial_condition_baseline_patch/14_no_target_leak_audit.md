# V7_03D no-target-leak audit

## Checks

- Selected files subset of train_pool/train candidate files: PASS
- Number of selected files outside candidate pool: 0
- Patch selectors: label_speed_balanced_random, label_load_balanced_random
- Selection uses val/test predictions or metrics: PASS (False)
- Evaluation split: val-only via common filelevel_eval
- Previous 03B outputs used for training: PASS (False; read-only post-hoc combination)

## Input hashes

- feature_csv: `${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv`
- feature_csv_sha256: `0cbaa5475a097a4b1a1339af551669df6a5b67d83165347855f0bb0051f3e108`
- split_csv: `${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv`
- split_csv_sha256: `ccd177b637b4093abbb539eb8bedca9b2160132c7540292e4b603085c7ce373b`
- old_03B_metric_by_run: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel\06_metric_by_run_with_bsm.csv`
- old_03B_metric_by_run_sha256: `54cfaaf4fc102c49622a2bbd6a980e7d968f85a0b7ca8d9e1c6ea4c23ce4e145`

## Combined metric table

- n_rows: 1080
- selectors: ['cbi_lucf_v1', 'condition_balanced_random', 'label_load_balanced_random', 'label_speed_balanced_random', 'label_uniform_random', 'random_budget']
