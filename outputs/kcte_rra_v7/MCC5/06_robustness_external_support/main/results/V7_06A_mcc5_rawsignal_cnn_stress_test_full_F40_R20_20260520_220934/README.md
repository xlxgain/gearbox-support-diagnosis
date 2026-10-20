# V7_06A MCC5 Raw-signal CNN Stress Test

```text
status=PASS
mode=full
run_namespace=kcte_rra_v7
fraction=0.4
budget=58
repeats=20
epochs=8
architectures=tiny_cnn,tiny_resnet
protocols=random_budget,label_uniform_random,cbi_lucf_v1
```

## Role

This folder is for raw-signal stress-test evidence only. It checks whether the coverage-risk pattern remains visible when raw windows are used directly. It is not a CNN/ResNet benchmark and not a SOTA claim.

## Key outputs

- `06_bsm_by_protocol_seed.csv`: selected-subset BSM / coverage-risk.
- `08_filelevel_metrics_by_run.csv`: formal file-level CNN metrics after window-to-file aggregation.
- `07_selected_files_training_audit.csv`: selected-files equals CNN train-loader files gate.
- `13_deep_bsm_reliability_summary.csv`: joined BSM + reliability summary.
- `16_deep_claim_gate.csv`: PASS/PARTIAL/REVIEW decision table.

## Metric directions

- BSM0 / support0 / lowcov / density-risk: lower is better.
- file_acc / macro-F1 / balanced_acc / G-mean / min_recall: higher is better.
- wrong files: lower is better.
