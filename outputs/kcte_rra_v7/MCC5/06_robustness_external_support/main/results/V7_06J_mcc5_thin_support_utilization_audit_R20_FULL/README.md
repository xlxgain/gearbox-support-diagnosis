# V7_06J Thin-Support Utilization Audit

```text
status=PASS
mode=full
source_r20_06a=${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934
repeats=20
budget=58
models=c63_lightgbm,tiny_cnn,tiny_resnet
protocols=label_uniform_random,cbi_lucf_v1
test_rows_used=0
```

## Main question

When LU has zero/thin same-concept support and CBI adds 1–2 real
training files, how much file-level true-class response is obtained by
C63+LightGBM, TinyCNN, and TinyResNet?

## Primary response

`delta_p_true = p_true_CBI - p_true_LU`

This is model-assigned true-class probability, not calibrated probability.

## Writing boundary

Use a strong deep-utilization claim only when the paired cross-model
claim gate is PASS. Otherwise write that utilization is architecture-
and class-dependent.

## Primary files

- `05_paired_thin_support_response_long.csv`
- `06_response_summary_by_model_transition.csv`
- `07_cross_model_paired_contrasts.csv`
- `08_repeat_variability_summary.csv`
- `10_panelB_plot_source.csv`
- `11_claim_gate.csv`
