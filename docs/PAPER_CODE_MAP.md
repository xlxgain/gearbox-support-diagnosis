# Paper and code correspondence

The RESS manuscript experiments use the retained V7 execution records. The
registries below identify research components independently of final manuscript
figure/table numbering. No final manuscript with authoritative captions is
included, so final numbers are not assigned here.

## Methods

| Research component | Implementation and interface |
|---|---|
| File-level support / BSM | [bsm_metrics.py](../src/kcte_rra_v7/common/bsm_metrics.py): `BSMConfig`, `compute_bsm_audit_from_reference` |
| Training-file selection / CBI-LUCF | [v5_common_cbi_selectors.py](../src/kcte_rra_v7/common/v5_common_cbi_selectors.py): `CBIConfig`, `select_cbi_lucf`, random and label/condition-balanced comparators |
| Diagnostic evaluation | [v5_common_filelevel_eval.py](../src/kcte_rra_v7/common/v5_common_filelevel_eval.py): `EvalConfig`, `aggregate_window_to_file_prediction`, `compute_file_level_metrics` |
| Signal/feature contracts | [v5_common_signal_feature_contract.py](../src/kcte_rra_v7/common/v5_common_signal_feature_contract.py) |
| Independent saved-result reconstruction | [offline.py](../gearbox_support/offline.py), invoked by `tools/rebuild_results.py` |

The `v5_common_*` filenames within **V7/common** are historical names. They
identify the modules used by V7; substituting similarly named V5 modules would
change the implementation lineage.

Selection operates on distinct training-pool files with declared label/condition
metadata. BSM counts support from the selected reference files, not their windows.
Diagnosis averages window probabilities per file before scoring files equally.
Numerical examples, deterministic selection, rejection of validation/test pools,
and split checks are exercised by [the tests](../tests/).

## Experiments and saved evidence

Paths below are relative to the repository root. Exact training scripts,
configurations and authoritative manifests are linked in
[entrypoints.json](../configs/entrypoints.json). The result catalog is
[baseline_results.json](../configs/baseline_results.json).

| Manuscript component | Source under `src/kcte_rra_v7/` | Saved evidence under `outputs/kcte_rra_v7/` |
|---|---|---|
| Protocol ladder | `mcc5/01_protocol_ladder/` (01B/01C, summarized by 01D) | `MCC5/01_protocol_ladder/main/results/V7_01D_protocol_ladder_writing_lock_pack/` |
| BSM/support–error association | `mcc5/02_bsm_coverage_risk/` (02A–02E) | `MCC5/02_bsm_coverage_risk/main/results/V7_02E_bsm_measurement_writing_lock_pack/` |
| Same-budget classical selection | `mcc5/03_coverage_aware_cbi/` (parallel 03B; 03C/03E summaries) | `MCC5/03_coverage_aware_cbi/main/results/V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel/` |
| Failure anatomy | `mcc5/04_failure_anatomy_cdm/` (04A–04G) | `MCC5/04_failure_anatomy_cdm/main/results/V7_04G_failure_anatomy_cdm_writing_lock_pack/` |
| Aalto and Paderborn evaluation | `external/` (05A/05B/05D), `external_support/` (05E) | `external_support/main/results/V7_05A_external_crossplatform_cbi_2budget_3clf/` |
| MCC5 raw-signal R20 FULL | `mcc5/06_robustness_external_support/_r20_patched/` (patched 06A–06E) | `MCC5/06_robustness_external_support/main/results/V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934/` |

The R20 FULL source authority is the successful `06F...full_then_downstream_v4`
orchestration manifest and its five patched programs. Unpatched 06A and the
separate 06J audit are not interchangeable execution sources.

The writing packs contain source registries, claim boundaries and historical
summaries. Their presence alone does not establish that every scientific claim
has been independently validated. Aalto uses **acc3, acc4, acc1**; this preserves
the experimental input without certifying its historical selection procedure.
The 04E/06J limitations and unconfirmed final figure mappings are recorded in
[reproduction scope](REPRODUCTION_STATUS.md).

## Reconstructing evidence

`tools/rebuild_results.py` independently checks nine sets of numerical results.
MCC5 and R20 scoring begins with saved file predictions; external evaluation
begins with saved per-run metrics. `tools/rebuild_legacy_assets.py` runs original
03C or 05D analysis on saved tables and compares ten tables in total. Both write
fresh outputs under `runs/`; neither retrains models.

[numerical_artifacts.csv](../reports/numerical_artifacts.csv) records numerical
artifact checks; [paper_items.csv](../reports/paper_items.csv) records the limits
of final numbered manuscript correspondence. Rendered plots should not be
presented as verified final manuscript layouts.
