# Gearbox Support Diagnosis

Research code candidate for **file-level training support, zero-support risk,
density-aware BSM and coverage-balanced intervention (CBI)** under multiple
operating conditions and few independent training records. Includes MCC5, Aalto,
Paderborn, paired-error analyses and TinyCNN/TinyResNet raw-signal stress tests.

**Reviewable public candidate; complete training reproduction has not been run.**
Historical V7 results are the working baseline. Aalto retains `acc3, acc4, acc1`.
Aalto sensor selection, 04E nearest-neighbor normalization and 06J/R20 differences
remain **unresolved**. No SMOKE results replace FULL and no scores were edited.

[中文说明](docs/USAGE_ZH.md) · [Data](docs/DATASETS.md) ·
[Reproduction status](docs/REPRODUCTION_STATUS.md) · [Architecture](docs/ARCHITECTURE.md)

## Evidence levels

| Level | Scope |
|---|---|
| Historical results saved | Original V7 manifests, splits, small run tables and source hashes |
| Offline numerical reproduction | Nine checks: file predictions→MCC5/R20 metrics; summaries; paired errors; BSM |
| Real-data execution | One MCC5 smoke: one budget/repeat, LightGBM, explicit CBI-LUCF and Label-uniform |
| Full training reproduction | **Not performed**; no 20-repeat training rerun |
| Final Table3–6/Figure3–6 identity and layout | Not fully bound to final captions; see the per-item registry |

Offline checks use absolute tolerance `1e-11`; errors are at floating-point rounding
scale. Aalto/Paderborn checks start from **saved run metrics**, not independent
reevaluation of their full prediction banks. This does not resolve sensor selection.

## Quick start without datasets

Run from a checkout. **Python3.13.13/Windows** was exercised. Syntax requires
Python≥3.11; other interpreter/OS combinations are not locally verified.

```bash
python -m venv .venv
# Activate: source .venv/bin/activate  (PowerShell: .venv\Scripts\Activate.ps1)
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -B -m unittest discover -s tests -v
python -B tools/check_candidate.py
python -B tools/show_baseline.py
python -B tools/rebuild_results.py --tag my-offline-check
python -B tools/rebuild_legacy_assets.py --module cbi --tag my-cbi-assets
python -B tools/rebuild_legacy_assets.py --module external --tag my-external-assets
```

The rebuild creates checked CSVs, a verification report and three PDF **review
plots** in `runs/my-offline-check/`. Existing run directories are rejected.
No raw signals, C63 tables, tensors, weights or PyTorch are needed. Observed
versions are in `constraints-observed.txt`, not an exact historical lock.
Hosted CI configuration is supplied but has not been run on GitHub.

The legacy-asset commands also rerun the actual 03C/05D statistics/plot scripts:
10 CSVs were compared successfully and six original-named PNGs rendered. Their
final manuscript Figure/Table numbers have not been assigned by inference.

## Structure

```text
gearbox_support/       New execution and independent statistics infrastructure
src/kcte_rra_v5/       Selected original data/feature/tensor preparation
src/kcte_rra_v6/       Minimal separate metadata-bridge dependency
src/kcte_rra_v7/       Actual algorithms, experiments, statistics, R20 patched sources
scripts/              Historical metadata bridge programs
configs/              External paths, input hashes and entrypoint catalog
data/                 File metadata, frozen splits and small contracts
outputs/              Historical lightweight evidence; machine roots redacted
results/evidence/     Compact file-level predictions/support with provenance
results/rebuilt/      Rebuilt tables, review plots and numerical verification
tests/                Numerical, split, safety and evidence tests
tools/                Wrappers, offline rebuild and publication checks
docs/                 Data, execution, reproduction status, Chinese guidance
provenance/           Original/public SHA256 mapping and transformations
reports/              Executed checks, artifact registries and release review
internal/             Explicit unresolved issues
runs/                 Ignored isolated workspaces, never historical destinations
```

## External data and experiments

Obtain datasets from the providers in [DATASETS.md](docs/DATASETS.md). Copy
`configs/paths.example.json` to ignored `configs/paths.local.json`; put large
inputs outside the repository. Classical input SHA256 must match the historical
contract before execution. Nothing is downloaded automatically.

Plan/verify first; **no training without `--execute`**:

```bash
python -B tools/run_experiment.py mcc5 --paths configs/paths.local.json --verify-inputs
python -B tools/run_experiment.py external --dataset Aalto --paths configs/paths.local.json --verify-inputs
python -B tools/run_experiment.py external --dataset Paderborn --paths configs/paths.local.json --verify-inputs
python -B tools/run_experiment.py deep --paths configs/paths.local.json --verify-inputs
python -B tools/prepare_data.py --dataset MCC5 --paths configs/paths.local.json
```

The exercised restricted real-data command, with the verified MCC5 C63 available:

```bash
python -B tools/run_experiment.py mcc5 --paths configs/paths.local.json --tag my-mcc5-smoke --smoke-selectors cbi_lucf_v1 label_uniform_random --execute
```

This explicit smoke subset is not a full historical rerun. `--mode full` selects
20-repeat settings and can be expensive; it was **not** run here. Deep execution
needs `requirements-deep.txt` and the external tensor bank and is unvalidated here.

The two exercised smoke rows also match the historical same-seed metrics exactly;
this validates those two tasks, not the rest of the 20-repeat experiment matrix.

Wrappers create fresh `runs/<tag>` roots, copy small metadata/code and log path-only
adaptations for separators, source-directory case and external inputs. They do not
merge algorithms or change fixed splits, metrics or seed defaults. Classical runs
use one worker/thread for resource control. Raw preparation exposes inventory only;
full raw→C63/tensor commands remain conditional on external window indexes/path
rebasing. See [execution boundaries](docs/DATA_AND_EXECUTION.md).

## Statistics and paper artifacts

`results/rebuilt/verification.json` and `reports/numerical_artifacts.csv` record
actual rebuilds. `reports/paper_items.csv` lists Table3–6 and Figure3–6 separately.
The final manuscript/captions are needed to lock all numbers. Review plots are not
claimed as replicas of final layouts. The 59.0% joint criterion and Figure6 FULL
nearest-neighbor provenance remain unverified; no SMOKE substitution is made.

## Provenance and publication decisions

The R20 execution source is under `_r20_patched`, traced to the successful v4
runner. Historical alternatives remain distinct. Public evidence redacts local
machine roots; original/public hashes and transformations are separate in
`provenance/source_mapping_sha256.csv`. Numeric historical results are preserved.

See [open issues](internal/OPEN_ISSUES.md), [citation pending](CITATION.md) and
[license pending](LICENSE_PENDING.md). Authors must approve the license, authors
and citation, repository URL/DOI, final paper numbering and data-derived artifact
redistribution before release. No remote repository or upload was created.
