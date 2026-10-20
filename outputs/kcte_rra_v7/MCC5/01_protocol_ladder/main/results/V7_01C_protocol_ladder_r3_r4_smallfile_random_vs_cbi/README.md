# V7_01C Protocol Ladder R3/R4

```text
status=PASS
mode=full
fraction=0.4
budget=58
repeats=20
protocols=random_budget,label_uniform_random,cbi_lucf_v1
model=LightGBM
test_used=0
```

## Interpretation

R3 is random small-file strict file-level evaluation.
R4 is CBI-LUCF same-budget strict file-level preview.
Label-uniform is included as a controlled baseline when requested.

BSM is computed with `selected_files` as `reference_meta`, not the full train_pool.

## Next step

If PASS, run V7_01D to lock the Protocol ladder evidence and writing boundaries.
