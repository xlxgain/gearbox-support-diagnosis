# Gearbox Support Diagnosis

## Project Overview

This repository studies fault diagnosis across multiple operating conditions
when only a small number of independent training files are available. It
examines how the selected training files cover fault classes and operating
conditions, how gaps in that support relate to diagnostic errors, and how file
selection affects performance at a fixed training budget.

MCC5-THU is the main gearbox benchmark. Aalto gearbox data and Paderborn bearing
data provide additional evaluations. The repository includes experiment code,
fixed data splits, saved results, and tools for rebuilding statistics and figures.

This is the **V7 experimental baseline associated with the RESS manuscript**.
The Aalto input contract retains **acc3, acc4, acc1** in that order. This
identifies the channels used in the saved experiments; it does not establish
that the historical sensor-selection procedure has been independently verified.
Saved run manifests, input hashes and reported results define the baseline.

[中文使用说明](docs/USAGE_ZH.md) · [Paper–code correspondence](docs/PAPER_CODE_MAP.md)
· [Detailed reproduction scope](docs/REPRODUCTION_STATUS.md)

## Research Scope and Main Features

- **File-level support measurement:** count independent training files sharing
  a target file's fault label and declared operating-condition combination.
  BSM metrics describe absent support and support density.
- **Training-file selection:** compare random, label-uniform,
  condition-balanced, and coverage-aware CBI-LUCF selection at equal budgets.
- **Diagnostic evaluation:** aggregate window probabilities into file
  predictions and calculate accuracy, macro-F1, balanced accuracy, and the
  geometric mean of class recalls.
- **Performance analysis:** summarize repeated runs, compare paired file errors,
  and examine associations between support coverage and errors.
- **Model comparisons:** LightGBM, RBF SVM, and logistic regression on prepared
  features; TinyCNN and TinyResNet on MCC5 raw-signal windows.

Support measurements are descriptive and do not establish causality. Selection
uses the training pool and declared metadata; target performance must not guide
selection. The documented experiment entry points evaluate the validation split;
their reported scores should not be interpreted as held-out test scores.

## Repository Structure

```text
gearbox_support/       Execution wrappers, path handling, offline statistics
src/kcte_rra_v5/       Dataset, feature, and tensor preparation code
src/kcte_rra_v6/       Metadata and signal-contract dependencies
src/kcte_rra_v7/       Selection, support metrics, experiments, and analysis
scripts/              Metadata preparation utilities
configs/              Path template, input hashes, experiment/result catalogs
data/                 File metadata, fixed splits, and feature contracts
outputs/              Saved experiment tables and manifests
results/evidence/     Compact file predictions and support observations
results/rebuilt/      Previously rebuilt statistics and figures
tools/                User-facing command-line entry points
tests/                Numerical, split, evidence, and runtime checks
docs/                 Supporting documentation
provenance/           Source and artifact provenance
reports/              Validation records
runs/                 Local generated outputs (ignored by Git)
```

## Requirements and Installation

Python **3.11 or later** is required by `pyproject.toml`; local verification used
Python **3.13 on Windows**. Core dependencies are
listed in [requirements.txt](requirements.txt); PyTorch is optional and needed
only for deep-model training.

Use a source checkout: the commands need the accompanying `configs/`, `data/`,
`outputs/`, and `results/evidence/` directories. A standalone installed wheel
does not supply those research assets. Run all commands from the repository
root. Create a virtual environment:

```sh
python -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or in a POSIX shell:

```sh
source .venv/bin/activate
```

Install the dependencies and package:

```sh
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
python -m pip install --index-url https://pypi.org/simple -e . --no-deps
python -m pip check
```

[constraints-observed.txt](constraints-observed.txt) records an earlier observed
environment; it is not a lock file for the original training runs.

## Dataset Access and Preparation

Raw datasets are not distributed with this repository. Obtain them from their
original providers and follow the applicable access, citation, and use terms:

| Dataset | Original source | Role |
|---|---|---|
| MCC5-THU | [Dataset authors' repository](https://github.com/liuzy0708/MCC5-THU-Gearbox-Benchmark-Datasets) | Main gearbox experiments |
| Aalto Gear Failure Dataset, 3012 Hz | [Aalto research portal](https://research.aalto.fi/en/datasets/aalto-gear-failure-dataset-3012hz/) | Additional gearbox evaluation |
| Paderborn | [University Bearing DataCenter](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter) | Additional bearing evaluation |

Large feature tables, window indexes, raw-signal tensors, and model weights are
also excluded. Viewing saved results and rebuilding the supplied statistics do
not require these inputs.

Create the local path configuration using this cross-platform command:

```sh
python -c "from pathlib import Path; p=Path('configs/paths.local.json'); p.exists() or p.write_bytes(Path('configs/paths.example.json').read_bytes())"
```

Edit `configs/paths.local.json`, keeping the template's other fields:

| Configuration field | Required input |
|---|---|
| `external_raw_data.MCC5`, `.Aalto`, `.Paderborn` | Extracted raw-data directories for inventory/preparation |
| `external_feature_csv.MCC5`, `.Aalto`, `.Paderborn` | Prepared C63 CSV for each classical experiment |
| `external_mcc5_tensor_bank` | Directory containing `X_raw_windows_float32.npy` and `tensor_bank_index.csv` for deep experiments |

Use absolute paths or paths relative to the configuration file's directory.
In JSON, use forward slashes or escaped backslashes for Windows paths. Leave
unused inputs as `null`. Local configuration is ignored by Git.

Classical runs require the exact prepared feature inputs identified by SHA256
in [configs/external_inputs.json](configs/external_inputs.json). The wrapper
checks those hashes before training. For the tensor bank, it records observed
hashes; no historical full-file hash is available to establish byte identity.

The supplied split CSVs define the baseline partitions:

| Dataset | Training pool | Validation | Test | Split location under `data/kcte_rra_v5/` |
|---|---:|---:|---:|---|
| MCC5 | 144 | 48 | 48 | `MCC5/02_splits/fixed_split_assignments.csv` |
| Aalto | 250 | 157 | 18 | `Aalto/02_splits/fixed_split_assignments.csv` |
| Paderborn | 1600 | 480 | 479 | `Paderborn/02_splits/paderborn_fixed_split_assignments.csv` |

Preparation sources are retained under `src/kcte_rra_v5/`. The preparation
wrapper below plans an MCC5 raw-data inventory; add `--execute` to write it into
a new workspace. It does not generate features, tensors, or new splits.

```sh
python -B tools/prepare_data.py --dataset MCC5 --paths configs/paths.local.json --tag mcc5-inventory
```

The same wrapper accepts `--dataset Aalto` or `--dataset Paderborn`. A complete
raw-to-feature/tensor run also requires external window indexes, dataset-specific
contracts, and relocation of paths stored in those indexes. No single validated
end-to-end preparation command is provided.

## Quick Start

These commands require no external datasets and do not train models:

```sh
python -B -m unittest discover -s tests -v
python -B tools/check_candidate.py
python -B tools/show_baseline.py
python -B tools/rebuild_results.py --tag readme-offline
```

The tests cover file-level metrics, support counts, selectors, split integrity,
and runtime guards. The candidate check inspects imports, source integrity, and
data contracts. `show_baseline.py` reads saved summaries. The rebuild writes
recomputed CSVs, three PDF plots, and `verification.json` to
`runs/readme-offline/`.

Use a new `--tag` for each run; existing output directories are rejected.

## Reproducing Experiments

Training requires the external inputs configured above. Without `--execute`,
the wrapper displays a plan and does not train. Planning still requires the
relevant input paths to exist. Check the MCC5 feature hash first:

```sh
python -B tools/run_experiment.py mcc5 --paths configs/paths.local.json --verify-inputs
```

For a restricted MCC5 smoke run (one budget, one repeat, LightGBM, two selectors):

```sh
python -B tools/run_experiment.py mcc5 --paths configs/paths.local.json --tag mcc5-smoke --smoke-selectors cbi_lucf_v1 label_uniform_random --execute
```

The full classical settings use 20 repeats. MCC5 compares four selectors and
three classifiers at training fractions 0.2, 0.4, and 0.6. External evaluations
use three classifiers at fractions 0.2 and 0.4. Run each dataset separately:

```sh
python -B tools/run_experiment.py mcc5 --paths configs/paths.local.json --tag mcc5-full --mode full --execute
python -B tools/run_experiment.py external --dataset Aalto --paths configs/paths.local.json --tag aalto-full --mode full --execute
python -B tools/run_experiment.py external --dataset Paderborn --paths configs/paths.local.json --tag paderborn-full --mode full --execute
```

For deep training, install the optional dependencies and supply the MCC5 tensor
bank. Full mode uses TinyCNN and TinyResNet, three selection protocols, a 0.4
training fraction, 20 repeats, and up to eight epochs per fit:

```sh
python -m pip install --index-url https://pypi.org/simple -r requirements-deep.txt
python -B tools/run_experiment.py deep --paths configs/paths.local.json --verify-inputs
python -B tools/run_experiment.py deep --paths configs/paths.local.json --tag deep-full --mode full --execute
```

Full runs can require substantial time and memory. Each execution creates an
isolated `runs/<tag>/` workspace with `execution_plan.json`, `execution.log`,
`path_adaptations.json`, and experiment outputs beneath `outputs/`. The wrappers
use the source paths recorded in [configs/entrypoints.json](configs/entrypoints.json)
and preserve the supplied fixed splits.

**Validation scope:** dataset-free checks and reconstruction are locally tested.
The saved [MCC5 smoke record](reports/real_data_smoke.json) covers only the
restricted two-selector configuration. Complete training and end-to-end raw-data
preparation have not been rerun. See [reproduction scope](docs/REPRODUCTION_STATUS.md)
for evidence and limitations. GitHub Actions checks Python 3.11/3.13 on Linux
and Windows when triggered; hosted CI success is not asserted here.

## Outputs and Result Interpretation

Saved outputs are indexed by [configs/baseline_results.json](configs/baseline_results.json).
Offline rebuilds leave those outputs unchanged and write to fresh run directories.

To regenerate the CBI and external-evaluation tables and figures from saved
results using the original statistics/plotting scripts:

```sh
python -B tools/rebuild_legacy_assets.py --module cbi --tag readme-cbi
python -B tools/rebuild_legacy_assets.py --module external --tag readme-external
```

Each command writes tables and PNG figures to `runs/<tag>/artifacts/` and a
`verification.json` beside that directory. Matching historical CSVs are compared
with absolute tolerance `1e-11`.

| Output from `rebuild_results.py` | Interpretation |
|---|---|
| `mcc5_metrics_recomputed.csv`, `mcc5_summary_recomputed.csv` | File-prediction metrics and repeated-run mean/sample SD |
| `aalto_summary_recomputed.csv`, `paderborn_summary_recomputed.csv` | Summaries rebuilt from saved per-run metrics |
| `r20_metrics_recomputed.csv`, `r20_summary_recomputed.csv` | Deep-experiment metrics rebuilt from saved file predictions |
| `r20_bsm_recomputed.csv` | Support metrics rebuilt from selected files and metadata |
| `paired_error_states_recomputed.csv` | Persistent errors, regressions, rescued files, and stable correct predictions |
| `classical_macro_f1.pdf`, `r20_macro_f1.pdf`, `paired_error_states.pdf` | Diagnostic plots of rebuilt results |
| `verification.json` | Numerical comparisons, input hashes, and scope of checks |

Accuracy, macro-F1, balanced accuracy, and geometric mean recall are higher-is-better
metrics. `bsm0_rate` is the fraction of evaluated files with no matching
label-condition support in the selected training files. Density risk uses
`exp(-alpha * support_count)`; larger values indicate less support. These counts
refer to distinct files, not windows. Repeated-run standard deviations describe
variation over training selections and seeds, not confidence intervals.

Check the evaluated split, classifier, selector, budget, and repeat count before
comparing rows. Offline reconstruction verifies arithmetic on saved evidence;
it does not retrain models. In particular, Aalto and Paderborn summary checks do
not independently reevaluate file predictions. Generated plots are not verified
replicas of final numbered manuscript figures, and no final figure/table numbering
is assigned here.

## Citation

Confirmed paper and software citation metadata are not yet available. See
[CITATION.md](CITATION.md) for citation status. No paper title, DOI, or
bibliographic entry is asserted here. Cite each dataset according to its provider's
instructions when using it.

## License

A code license has not yet been selected. See
[LICENSE_PENDING.md](LICENSE_PENDING.md); this repository currently makes no
open-source license grant. Dataset use remains subject to the providers' terms.
