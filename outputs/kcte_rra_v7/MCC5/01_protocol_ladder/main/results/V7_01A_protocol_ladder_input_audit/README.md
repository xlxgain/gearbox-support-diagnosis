# V7_01A Protocol Ladder Input Audit

```text
status=PASS
script_version=fixed_public_common_signal_contract
common_signal_contract_source=src.kcte_rra_v7.common.v5_common_signal_feature_contract
public_validate_feature_frame_status=PASS
n_window_rows=11280
n_files=240
n_feature_cols_public=63
n_test_rows_used_for_model_training_selection=0
```

This fixed audit uses the public common signal-feature contract to validate C63 feature identity/count/order.

The previous 70-feature failure came from counting numeric metadata as classifier features. Public feature detection uses `feature_columns_from_df()`, which selects only signal-derived `__time__` / `__wpt__` feature columns.
