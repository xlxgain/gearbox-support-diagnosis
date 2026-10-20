# V7_03D partial-condition baseline patch key claims

## Status

```text
V7_03D partial-condition baseline patch = COMPLETED
Added selectors = label_speed_balanced_random, label_load_balanced_random
Purpose = stress-test whether CBI-LUCF is reducible to partial label-condition balancing
```

## Claim gate

| claim                                                          | status   | evidence                                                                                                                                     | caveat                                                                                                                                   |
|:---------------------------------------------------------------|:---------|:---------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| CBI-LUCF remains favorable against label_speed_balanced_random | PARTIAL  | file_acc range=-0.008 to 0.074; file_macro_f1 range=-0.015 to 0.067; file_gmean range=0.010 to 0.078; density_risk_a1p0 range=0.012 to 0.042 | Partial-condition baselines test whether CBI gains are reducible to label-speed or label-load balancing.                                 |
| CBI-LUCF remains favorable against label_load_balanced_random  | PASS     | file_acc range=0.015 to 0.082; file_macro_f1 range=0.014 to 0.077; file_gmean range=0.002 to 0.135; density_risk_a1p0 range=0.029 to 0.052   | Partial-condition baselines test whether CBI gains are reducible to label-speed or label-load balancing.                                 |
| CBI-LUCF is not merely label-speed balancing                   | PARTIAL  | file_macro_f1 range=-0.015 to 0.067; density_risk_a1p0 range=0.012 to 0.042                                                                  | If diagnostic gains are partial but density-risk improves, describe label-speed as the strongest partial baseline rather than a failure. |
| CBI-LUCF holds under expanded baseline set                     | PASS     | density_risk_a1p0 range=0.012 to 0.127; bsm0_rate range=0.011 to 0.274; file_macro_f1 range=0.007 to 0.127                                   | Expanded set is stricter than primary label-uniform baseline; use baseline-specific caveats where needed.                                |
| No target leakage in 03D patch                                 | PASS     | Patch selectors draw only from train_pool/train candidates; evaluation remains val-only; previous 03B is read only for post-hoc combination. | See no_target_leak_audit.md and U_select_manifest.json.                                                                                  |

## How to use in paper

The main CBI claim should still be anchored on label-uniform random because it controls ordinary class-balancing effects. The partial-condition baselines should be used as stress tests:

```text
1. label_speed_balanced_random tests whether MCC5 gains are merely speed-aware balancing.
2. label_load_balanced_random tests whether load balancing alone explains the gains.
3. CBI-LUCF should be described as full label-speed-load coverage intervention.
```

If label-speed is close to CBI on some diagnostic metrics, this is consistent with BSM 02B: speed is the dominant condition-fracture axis in MCC5. The key question is whether CBI still reduces full BSM0 / density-risk and maintains file-level reliability under the expanded baseline set.
