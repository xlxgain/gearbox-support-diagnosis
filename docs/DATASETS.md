# External datasets and immutable input contracts

Download data from the providers; no downloader or raw dataset is included:

| Dataset | Provider / acquisition page |
|---|---|
| MCC5-THU gearbox benchmark | [Dataset authors' repository](https://github.com/liuzy0708/MCC5-THU-Gearbox-Benchmark-Datasets) |
| Aalto Gear Failure Dataset 3012 Hz | [Aalto research portal](https://research.aalto.fi/en/datasets/aalto-gear-failure-dataset-3012hz/) and its linked [Mendeley Data record](https://data.mendeley.com/datasets/fywnj597d8/2) |
| Paderborn bearings | [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter) |

These are acquisition links, not assertions that a newly downloaded release is
byte-identical to the historical local data. Provider access and redistribution
terms should be checked by the user. No data is downloaded during validation.

Copy `configs/paths.example.json` to `configs/paths.local.json` and fill absolute
external paths. Relative paths, if used, are resolved against the configuration
file's directory. Do not put raw data, features, tensors or weights in Git.

```json
{
  "external_feature_csv": {
    "MCC5": "/external/features/mcc5_C63.csv",
    "Aalto": "/external/features/aalto_C63.csv",
    "Paderborn": "/external/features/paderborn_C63.csv"
  },
  "external_raw_data": {
    "MCC5": "/external/raw/MCC5",
    "Aalto": "/external/raw/Aalto",
    "Paderborn": "/external/raw/Paderborn"
  },
  "external_mcc5_tensor_bank": "/external/mcc5_tensor_bank"
}
```

Keep the other fields of the example file. Windows forward slashes are accepted,
as are backslashes. No hard link or writable mount into the input trees is made.

## Frozen file splits

MCC5 has 144/48/48 train_pool/val/test files. Aalto has 250/157/18 distinct full
relative paths. Paderborn has 1600/480/479 records with mutually exclusive bearing
codes across splits. The copied split CSVs, not regenerated random partitions,
define this candidate's baseline.

The baseline Aalto feature contract remains **acc3, acc4, acc1**. Its selection
dispute is open; neither the input features nor old scores were replaced.

## Precomputed input verification

`configs/external_inputs.json` records historical C63 hashes. Classical wrappers
refuse different hashes before execution. The tensor-bank manifest does not
provide a trustworthy full X-file hash; the wrapper records an observed SHA256
without claiming historical tensor identity. Tensor numeric/index verification
and deep training remain pending.

## Upstream reconstruction boundary

`tools/prepare_data.py` is a usable **inventory-only** wrapper around original V5
programs. It writes into a new `runs/<tag>` root and never reselects sensors or
regenerates fixed splits. The original 00E/00M, 08B/08C and 09D2/09E/09G sources
are retained. A complete raw-to-C63/tensor preparation command is intentionally
not advertised as validated: window-level indexes are external, old absolute
path columns need rebasing, and dataset-specific prepared contracts must be
matched. See [DATA_AND_EXECUTION.md](DATA_AND_EXECUTION.md).
