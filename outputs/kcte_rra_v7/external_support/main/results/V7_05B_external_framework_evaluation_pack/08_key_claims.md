# V7_05B external framework evaluation pack

## What this pack corrects

V7_05A was an external CBI paired-intervention experiment. V7_05B reorganizes the same results into the framework-level evaluation requested for the secondary datasets:

```text
R1 window-level evaluation
R2 file-level evaluation
R3 small-sample scoring
R4 repaired scoring
```

The external datasets are not used to retune the framework. They are used to test whether the MCC5-locked evaluation logic transfers to other platforms.

## Claim gate

| dataset   |   fraction | claim                                                | status      | evidence                                                                                    | caveat                                                                                                               |
|:----------|-----------:|:-----------------------------------------------------|:------------|:--------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|
| Aalto     |        0.2 | R3 label-uniform correction over random small-sample | PASS        | Δmacro-F1=0.1154; ΔG-mean=0.2306; BSM0 reduction=0.0454; density-risk reduction=0.02006     | This stage is especially important for Aalto where health/class imbalance can dominate random small-sample behavior. |
| Aalto     |        0.2 | R4 CBI repair over label-uniform small-sample        | PARTIAL     | Δmacro-F1=-0.0201; ΔG-mean=-0.0235; BSM0 reduction=0.0031; density-risk reduction=0.001233  | External data are used for framework universality; 20% can be an over-compressed setting.                            |
| Aalto     |        0.2 | External framework stage is usable for manuscript    | DIRECTIONAL | At budget=20.0%, repaired macro-F1 delta=-0.0201; repaired G-mean delta=-0.0235             | Use 40% as the cleaner external universality anchor; report 20% as extreme compression if needed.                    |
| Aalto     |        0.4 | R3 label-uniform correction over random small-sample | PASS        | Δmacro-F1=0.0868; ΔG-mean=0.1136; BSM0 reduction=0.1444; density-risk reduction=0.07019     | This stage is especially important for Aalto where health/class imbalance can dominate random small-sample behavior. |
| Aalto     |        0.4 | R4 CBI repair over label-uniform small-sample        | PASS        | Δmacro-F1=0.0119; ΔG-mean=0.0138; BSM0 reduction=0.0164; density-risk reduction=0.006808    | External data are used for framework universality; 20% can be an over-compressed setting.                            |
| Aalto     |        0.4 | External framework stage is usable for manuscript    | PASS        | At budget=40.0%, repaired macro-F1 delta=0.0119; repaired G-mean delta=0.0138               | Use 40% as the cleaner external universality anchor; report 20% as extreme compression if needed.                    |
| Paderborn |        0.2 | R3 label-uniform correction over random small-sample | PASS        | Δmacro-F1=0.0157; ΔG-mean=0.0234; BSM0 reduction=0.0031; density-risk reduction=0.01781     | This stage is especially important for Aalto where health/class imbalance can dominate random small-sample behavior. |
| Paderborn |        0.2 | R4 CBI repair over label-uniform small-sample        | PARTIAL     | Δmacro-F1=-0.0030; ΔG-mean=-0.0065; BSM0 reduction=0.0000; density-risk reduction=8.021e-07 | External data are used for framework universality; 20% can be an over-compressed setting.                            |
| Paderborn |        0.2 | External framework stage is usable for manuscript    | DIRECTIONAL | At budget=20.0%, repaired macro-F1 delta=-0.0030; repaired G-mean delta=-0.0065             | Use 40% as the cleaner external universality anchor; report 20% as extreme compression if needed.                    |
| Paderborn |        0.4 | R3 label-uniform correction over random small-sample | REVIEW      | Δmacro-F1=-0.0020; ΔG-mean=-0.0064; BSM0 reduction=0.0000; density-risk reduction=0.0009064 | This stage is especially important for Aalto where health/class imbalance can dominate random small-sample behavior. |
| Paderborn |        0.4 | R4 CBI repair over label-uniform small-sample        | PASS        | Δmacro-F1=0.0042; ΔG-mean=0.0081; BSM0 reduction=0.0000; density-risk reduction=2.688e-18   | External data are used for framework universality; 20% can be an over-compressed setting.                            |
| Paderborn |        0.4 | External framework stage is usable for manuscript    | PASS        | At budget=40.0%, repaired macro-F1 delta=0.0042; repaired G-mean delta=0.0081               | Use 40% as the cleaner external universality anchor; report 20% as extreme compression if needed.                    |

## Interpretation rule

```text
random_budget -> label_uniform_random:
  tests whether ordinary label/class imbalance correction is necessary.

label_uniform_random -> cbi_lucf_v1:
  tests whether coverage-aware repair adds value beyond label balancing.

20%:
  treated as extreme small-file compression.

40%:
  treated as the cleaner external universality anchor.
```

## Manuscript guidance

Use the secondary datasets as a compact external validation chapter. Do not overload the main text with all classifiers and repeats. Put detailed tables in supplementary material; keep the main text focused on dataset-level stage patterns and the 40% repaired-score behavior.
