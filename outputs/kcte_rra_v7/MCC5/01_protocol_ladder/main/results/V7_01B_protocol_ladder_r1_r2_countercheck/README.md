# V7_01B Protocol Ladder R1/R2 Countercheck

```text
status=PASS
mode=full
repeats=20
signal_feature_contract_source=src.kcte_rra_v7.common.v5_common_signal_feature_contract
filelevel_eval_source=src.kcte_rra_v7.common.v5_common_filelevel_eval
model=LightGBM
n_features=63
test_used_for_training_or_selection=0
```

## Interpretation

R1 is the window-random optimistic reference. It is intentionally allowed to leak windows from the same file across train/eval and should not be interpreted as file-level diagnostic reliability.

R2 is strict file-level evaluation: train_pool files are used for training and val files are evaluated after public file-level probability aggregation.

## Next step

If PASS, run V7_01C for R3/R4 small-file random vs CBI preview.
