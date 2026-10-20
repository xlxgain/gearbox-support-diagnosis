# R20 Deep Writer Update Instructions

## Mandatory update

Use this pack to update all deep-module writing from R10 to R20.

```text
deep_source=R20
rows=120
repeats=20
architectures=2
protocols=3
n_status_fail=0
n_test_rows_used_max=0
```

## Use these data files

- `02_r20_main_result_table.csv`: main numerical values.
- `03_r20_cbi_deltas.csv`: CBI deltas against random and label-uniform.
- `04_r20_vs_r10_comparison.csv`: R20 vs old R10 comparison.
- `05_r20_claim_audit.csv`: claim audit.
- `06_r20_discussion_intro_anchor.csv`: Discussion lead-in / outlook wording.
- `R20_deep_writer_full_results.sqlite`: all imported R20 deep tables.

## Correct claim

CBI improves support exposure and average file-level reliability in raw-signal neural models, but does not by itself eliminate weak-class/tail-floor failures.

## Do not claim

- A new deep-learning method.
- A SOTA neural benchmark.
- Solved G-mean or weak-class recall.
- Validated BSM-guided PINN/GAN/group-DRO/loss weighting.

BSM/CDM-guided supervision is only a Discussion outlook.
