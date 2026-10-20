# V7 Protocol Ladder Writing Lock Source Brief

> Scope: MCC5 V7_01A/01B/01C consolidated protocol-ladder evidence for main-text writing.

## Status

```text
status=PASS
paper_position=Protocol ladder as reliability audit chain
paper_verdict=LOCKED_FOR_WRITING
missing_key_files=0
```

## Source directories

- **01A**: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\01_protocol_ladder\main\results\V7_01A_protocol_ladder_input_audit`
- **01B**: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\01_protocol_ladder\main\results\V7_01B_protocol_ladder_r1_r2_countercheck`
- **01C**: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\01_protocol_ladder\main\results\V7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi`

## Key summary

| ladder_stage                             | evaluation_unit         |   n_runs | file_budget                          |   accuracy_mean |   macro_f1_mean |   gmean_mean |   bsm0_rate_mean | key_message                                                                                   |
|:-----------------------------------------|:------------------------|---------:|:-------------------------------------|----------------:|----------------:|-------------:|-----------------:|:----------------------------------------------------------------------------------------------|
| R1_window_random                         | window                  |       20 | full train_pool/val or window-random |        0.891113 |        0.886107 |     0.870409 |       nan        | Window-random optimistic reference; not a file-level reliability claim.                       |
| R1_window_random_leaked_file_aggregation | leaked_file_aggregation |       20 | full train_pool/val or window-random |        0.996354 |        0.995437 |     0.993872 |       nan        | Leaked file aggregation after window-random split; exposes near-perfect reliability illusion. |
| R2_strict_file_level                     | strict_file_level       |       20 | full train_pool/val or window-random |        0.880208 |        0.873592 |     0.841755 |       nan        | Strict file-level countercheck; train_pool files to val files.                                |
| R4_CBI_LUCF_preview                      | strict_file_level       |       20 | 58                                   |        0.74375  |        0.74728  |     0.736405 |         0        | CBI same-budget preview: repairs complete blind spots and improves file-level reliability.    |
| R3_label_uniform_control                 | strict_file_level       |       20 | 58                                   |        0.689583 |        0.701838 |     0.688296 |         0.155208 | Label-uniform control: separates label balance from label-condition coverage.                 |
| R3_random_small_file                     | strict_file_level       |       20 | 58                                   |        0.61875  |        0.599242 |     0.420277 |         0.227083 | Random small-file subset: exposes small-budget coverage fracture.                             |

## Claim lock

| claim                                                                        | status   | evidence                                                                                          | writing_boundary                                                                                                  |
|:-----------------------------------------------------------------------------|:---------|:--------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|
| Protocol ladder input contract is clean.                                     | PASS     | 01A status=PASS; C63 public features=63; split_counts={'train_pool': 144, 'val': 48, 'test': 48}. | Can write input contract / split / C63 lineage, but not a performance claim.                                      |
| Window-random can create an optimistic reliability illusion.                 | PASS     | R1 leaked file aggregation acc=0.996354; R2 strict file-level acc=0.880208; cliff=-0.116146.      | Write as protocol audit, not as a claim that window-random is invalid for every task.                             |
| Small-file random selection exposes coverage fracture and lower reliability. | PASS     | Random BSM0=0.2270833333333333; random acc=0.61875; CBI acc=0.74375.                              | Can write R3 as small-file stress condition, not as a universal bound for all small datasets.                     |
| CBI gives benefit beyond label-uniform control.                              | PASS     | CBI acc=0.74375; LU acc=0.6895833333333333; CBI BSM0=0.0; LU BSM0=0.1552083333333333.             | Can write as label-condition coverage contribution, not as deployable optimal sampler claim.                      |
| CBI removes complete blind spots under F40 same-budget preview.              | PASS     | CBI mean BSM0=0.0; budget=58; runs=20.                                                            | Can write BSM0 repair under this formal MCC5 F40 design; do not claim all coverage dimensions are fully repaired. |
| Fixed-budget breadth-density trade-off is visible.                           | PASS     | CBI lowcov≤1=0.7666666666666667; support≥3=0.0.                                                   | Can write that BSM metrics have distinct meanings; do not say CBI fully thickens all concepts.                    |
| Protocol ladder is ready for main-text writing.                              | PASS     | 01A/01B/01C are consolidated into 01D writing lock.                                               | Use as reliability audit chain, not as standalone classifier SOTA evidence.                                       |

## Paper use

- Use as first evidence chain before BSM, CBI, Failure Anatomy, and robustness modules.
- Present R1 as an optimistic reference, not a valid deployment reliability claim.
- Present R4 as a same-budget coverage-aware preview, not as a universal sampler.
- Link the remaining lowcov/thickness boundary to later CDM and Discussion.
