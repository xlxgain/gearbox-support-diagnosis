# Data preparation and execution

Start with [dataset access and path configuration](DATASETS.md). Raw signals,
large feature tables, window indexes, tensors and trained weights are external
inputs. Saved small results and compact file-level evidence are included.

## Frozen inputs

| Dataset | Training pool / validation / test files | Historical feature location under `data/kcte_rra_v5/` |
|---|---|---|
| MCC5 | 144 / 48 / 48 | `MCC5/05_feature_sets/main_gearbox_xyz/C63_no_constant_time.csv` |
| Aalto | 250 / 157 / 18 | `Aalto/05_feature_sets/main_acc_top3_v5_00M/C63_no_constant_time.csv` |
| Paderborn | 1600 / 480 / 479 | `Paderborn/04_features/paderborn_C63_native_time_wpt_w8192_s8192.csv` |

These CSVs are intentionally absent. Point `external_feature_csv` in your local
configuration at exact prepared copies. SHA256 values in
[external_inputs.json](../configs/external_inputs.json) are checked before
classical training; incompatible inputs are rejected. Supplied split assignments
remain authoritative.

Aalto's channel order is **acc3, acc4, acc1**. No sensor reselection is part of
preparation. Historical selection programs are retained for provenance and
should not be interpreted as newly validated steps.

The MCC5 R20 manifest records a `9024 x 3 x 8192` raw-window bank with
`gearbox_vibration_x/y/z` channels. The tensor directory must contain
`X_raw_windows_float32.npy` and `tensor_bank_index.csv`. Observed hashes are
recorded; historical manifests do not establish full-file byte identity.

## Preparation lineage

| Dataset | Retained sequence under `src/kcte_rra_v5/` |
|---|---|
| MCC5 | `00_data_contract/`: 00B inventory, 00C metadata, 00D split, 00E windows, 00M features; `06_deep_support/`: tensors |
| Aalto | `08_external_replication/`: 08A contracts, 08B metadata/windows, 08C features, 08D feature lock |
| Paderborn | `09_paderborn_replication/`: 09A/B inventory/labels, 09C/D signal contracts, 09D2 exceptions, 09E features, 09G bearing-disjoint splits |

`tools/prepare_data.py` supports raw inventory in a new isolated workspace.
It does not regenerate splits, choose sensors, extract features or build tensors.
Retained feature/tensor sources require external window indexes, compatible
contracts and rebased raw-file paths. A complete raw-to-model pipeline has not
been validated in this public checkout.

## Input checks and execution

Relative external paths resolve against the **configuration file directory**,
including when that file is outside the checkout. JSON Windows paths use forward
slashes or escaped backslashes. Outputs remain under this checkout's `runs/`.

`tools/preflight.py --entry mcc5_03B --paths configs/paths.local.json` checks only
input presence. Its exit code is 0 when all inputs exist and 2 when any are
missing; it does not inspect contents or train. Entries `external_05A`
(both external datasets) and `mcc5_R20_FULL` are also supported.

Use `tools/run_experiment.py ... --verify-inputs` for feature-hash checks.
Without `--execute`, this wrapper returns a plan. With `--execute`, it copies
sources and small metadata into a new `runs/<tag>/`, logs path adaptations,
checks classical hashes and runs there. Existing directories are rejected.
Use the public wrappers: legacy scripts retain historical path/output assumptions.

See the [README](../README.md) for complete classical and deep commands. Source
checkout plus editable installation is supported; a wheel alone lacks dataset
contracts and saved evidence needed by the tools.

## Offline reconstruction boundary

Dataset-free reconstruction uses compact predictions for MCC5/R20 and saved
run metrics for Aalto/Paderborn. It verifies arithmetic and produces review
plots. Original 03C/05D analysis reconstructs selected historical tables and
figures. Other analyses may require omitted prediction banks or FULL embedding
evidence. See [reproduction scope](REPRODUCTION_STATUS.md) for precise limits.
