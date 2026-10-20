# V7_04B MCC5 error concentration and negative-control explanatory comparison

## Status

```text
V7_04B = ERROR_CONCENTRATION_AND_NEGATIVE_CONTROLS_READY
```

This step uses the V7_04A file-state bank and does not retrain classifiers.

## Claim gate

| claim                                                                                     | status   | evidence                                                                     | caveat                                                                                          |
|:------------------------------------------------------------------------------------------|:---------|:-----------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|
| Blind/thin full-LSL support structure exists under label-uniform baseline                 | PASS     | mean lowcov≤1 rows=636.3; mean lowcov≤2 rows=849.7                           | This is a structure-existence check, not an accuracy claim.                                     |
| Errors are over-represented in high full-LSL BSM regions                                  | PASS     | mean OR(lowcov≤1)=3.413; mean RD(lowcov≤1)=0.229; mean RD(top-density)=0.251 | Over-representation does not mean coverage explains all errors.                                 |
| Full label-speed-load BSM is stronger than label-only / condition-only / placebo risk     | PASS     | AUC full_lsl=0.678; label_only=0.493; condition=0.561; placebo=0.505         | AUC is an explanatory association screen, not a diagnostic model claim.                         |
| Full-LSL risk retains explanatory signal after label/condition/classifier/budget controls | PASS     | ΔAUC=0.0606; Δlogloss_improvement=0.0632; coef_density=0.4829                | Controls reduce confounding by label and condition, but this remains observational association. |
| Bootstrap uncertainty for full-LSL label-controlled regression is available               | PASS     | coef_density_CI=[0.3994, 0.5914]; ΔAUC_CI=[0.0447, 0.0811]                   | Use CI as uncertainty context; do not require every interval to exclude zero for narrative use. |

## What this step tests

```text
1. Whether blind/thin joint label-speed-load support regions exist under label-controlled small-sample baselines.
2. Whether wrong files are over-represented in high full-LSL BSM regions.
3. Whether full LSL-BSM is more informative than label-only, condition-only, partial, and placebo shuffled risks.
4. Whether full LSL risk retains explanatory signal after controlling label, speed, load, classifier, and budget.
```

## Label-controlled regression summary

| risk_family          | selector             |   n_rows |   n_files |   n_wrong |   wrong_rate |   base_auc |   risk_auc |    delta_auc |   base_ap |   risk_ap |     delta_ap |   base_log_loss |   risk_log_loss |   delta_log_loss_improvement |   coef_risk_density |   coef_risk_lowcov_le1 |   coef_risk_lowcov_le2 |   coef_risk_inverse_support |
|:---------------------|:---------------------|---------:|----------:|----------:|-------------:|-----------:|-----------:|-------------:|----------:|----------:|-------------:|----------------:|----------------:|-----------------------------:|--------------------:|-----------------------:|-----------------------:|----------------------------:|
| label_only           | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.750889 |  0.00179026  |  0.613519 |  0.617206 |  0.00368674  |        0.594125 |        0.59372  |                  0.000405361 |           0.169681  |             0          |            0           |                  0.19902    |
| speed_only           | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.750064 |  0.000965021 |  0.613519 |  0.618354 |  0.00483409  |        0.594125 |        0.593656 |                  0.000468891 |          -0.0525758 |             0          |            0           |                  0.347323   |
| load_only            | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.749801 |  0.000702048 |  0.613519 |  0.61535  |  0.00183009  |        0.594125 |        0.594223 |                 -9.80841e-05 |          -0.0294634 |             0          |            0           |                  0.227688   |
| condition_speed_load | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.752683 |  0.00358428  |  0.613519 |  0.619064 |  0.00554479  |        0.594125 |        0.592496 |                  0.0016295   |          -1.17541   |             0.49585    |            0.263948    |                  0.846567   |
| partial_label_speed  | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.798227 |  0.0491279   |  0.613519 |  0.734366 |  0.120847    |        0.594125 |        0.536879 |                  0.0572465   |          -0.940964  |             0.106744   |            0.112252    |                  2.0184     |
| partial_label_load   | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.75918  |  0.0100818   |  0.613519 |  0.636491 |  0.0229713   |        0.594125 |        0.585814 |                  0.00831082  |          -1.15954   |             0.116258   |            0.0812988   |                  1.52039    |
| full_lsl             | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.809694 |  0.0605953   |  0.613519 |  0.725398 |  0.111879    |        0.594125 |        0.530884 |                  0.0632409   |           0.482944  |             0.00179304 |            0.164889    |                  0.518624   |
| placebo_shuffled_lsl | label_uniform_random |     8640 |        48 |      3091 |     0.357755 |   0.749099 |   0.747572 | -0.00152633  |  0.613519 |  0.61268  | -0.000839275 |        0.594125 |        0.595782 |                 -0.00165661  |          -0.0252016 |             0.0678782  |           -0.000125304 |                  0.00644432 |

## Wording boundary

Allowed:

```text
Errors are over-represented in blind/thin joint label-condition support regions.
The full label-speed-load BSM provides stronger error-structure evidence than label-only or condition-only risks.
```

Forbidden:

```text
Coverage fracture explains all errors.
Feature-space support gap proves coverage fracture.
CBI rescues the failed files.
```
