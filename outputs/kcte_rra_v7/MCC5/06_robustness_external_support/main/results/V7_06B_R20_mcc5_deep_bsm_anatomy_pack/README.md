# V7_06B MCC5 Deep BSM Anatomy Pack

```text
status=PARTIAL_POSITIVE_STRESS_TEST
source_dir=${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934
created_at=2026-05-20 22:52:38
```

## Purpose

This pack does not train any model. It analyzes the V7_06A raw-signal TinyCNN/TinyResNet stress-test outputs and asks how deep models respond to different BSM metrics.

## Main outputs

```text
01_deep_metric_response_table.csv
02_deep_bsm_metric_rank_table.csv
03_deep_breadth_density_tradeoff.csv
04_deep_zero_recall_class_audit.csv
04B_deep_zero_recall_run_summary.csv
05_deep_architecture_interaction_by_run.csv
05B_deep_architecture_interaction_summary.csv
06_deep_seed_paired_delta_table.csv
06B_deep_seed_paired_delta_summary.csv
07_deep_claim_refinement.csv
08_deep_bsm_anatomy_manifest.json
output_hashes.csv
```

## Interpretation boundary

Use this as a deep stress-test anatomy pack. It can support claims about partial-positive architecture-level evidence, breadth-density trade-off, and weak-class reliability floors. Do not write it as a new deep model, neural benchmark, or proof that CBI solves all deep-learning failures.
