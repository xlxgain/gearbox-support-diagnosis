# V7_04D MCC5 dynamic file-class anatomy

## Status

```text
V7_04D = DYNAMIC_FILE_CLASS_ANATOMY_READY
```

This step decomposes the multi-run transition probabilities from V7_04C into file classes:

```text
stable_rescued
probabilistic_improved
stable_persistent_wrong
stable_regressed
probabilistic_regressed
stable_correct
unstable_mixed
```

## Claim gate

| claim                                                                                        | status   | evidence                                                                         | caveat                                                                                      |
|:---------------------------------------------------------------------------------------------|:---------|:---------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------|
| Dynamic file classes are available for label-uniform to CBI                                  | PASS     | rescue-like rows=37; regressed-like rows=16                                      | Rows are classifier-budget-file class records, not unique physical files.                   |
| Rescue-like files are more associated with blind/thin left support than stable-correct files | PARTIAL  | blind/thin rate rescue-like=1.000; stable-correct=1.000                          | This supports risk-aligned rescue enrichment, not deterministic repair.                     |
| Persistent wrong files include covered-support residuals                                     | REVIEW   | persistent covered_ge3 rate=0.041; blind/thin rate=1.000                         | Covered persistent residuals motivate 04E feature-space support-gap audit.                  |
| Regressed-like cases are explicitly monitored and limited                                    | PASS     | mean regressed-like rate=0.0370                                                  | Even if limited, regressions should be reported separately.                                 |
| Classifier-consensus anatomy is available                                                    | PASS     | files with ≥2/3 rescue-like classifier consensus=7; persistent-like consensus=24 | Consensus file counts aggregate over budgets; use detailed table for per-budget statements. |

## Dynamic class overview preview

| transition           | left_selector        | right_selector   | classifier         |   fraction |   budget | dynamic_class           |   n_files |   rate_files |   mean_delta_correct |   mean_p_rescued |   mean_p_persistent_wrong |   mean_p_regressed |   blind_or_thin_left_rate |   covered_ge3_left_rate |   mean_left_support |   mean_left_density_risk |
|:---------------------|:---------------------|:-----------------|:-------------------|-----------:|---------:|:------------------------|----------:|-------------:|---------------------:|-----------------:|--------------------------:|-------------------:|--------------------------:|------------------------:|--------------------:|-------------------------:|
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.2 |       29 | stable_rescued          |         1 |    0.0208333 |          0.45        |        0.5       |                 0.1       |          0.05      |                         1 |                0        |            0.7      |                 0.637431 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.2 |       29 | probabilistic_improved  |         9 |    0.1875    |          0.25        |        0.35      |                 0.272222  |          0.1       |                         1 |                0        |            0.488889 |                 0.733371 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.2 |       29 | stable_persistent_wrong |        11 |    0.229167  |          0.0409091   |        0.163636  |                 0.663636  |          0.122727  |                         1 |                0        |            0.468182 |                 0.731296 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.2 |       29 | stable_regressed        |         1 |    0.0208333 |         -0.55        |        0         |                 0.35      |          0.55      |                         1 |                0        |            0.7      |                 0.597473 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.2 |       29 | probabilistic_regressed |         1 |    0.0208333 |         -0.2         |        0.1       |                 0.35      |          0.3       |                         1 |                0        |            0.85     |                 0.522634 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.2 |       29 | stable_correct          |        12 |    0.25      |          0.1375      |        0.2       |                 0.0458333 |          0.0625    |                         1 |                0        |            0.679167 |                 0.597323 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.2 |       29 | unstable_mixed          |        13 |    0.270833  |         -3.20257e-18 |        0.238462  |                 0.261538  |          0.238462  |                         1 |                0        |            0.626923 |                 0.637113 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.4 |       58 | stable_rescued          |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.4 |       58 | probabilistic_improved  |         2 |    0.0416667 |          0.25        |        0.35      |                 0.25      |          0.1       |                         1 |                0        |            1.225    |                 0.402822 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.4 |       58 | stable_persistent_wrong |         5 |    0.104167  |          0.04        |        0.15      |                 0.68      |          0.11      |                         1 |                0        |            1.25     |                 0.400903 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.4 |       58 | stable_regressed        |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.4 |       58 | probabilistic_regressed |         2 |    0.0416667 |         -0.2         |        0.15      |                 0.3       |          0.35      |                         1 |                0        |            1.2      |                 0.433641 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.4 |       58 | stable_correct          |        33 |    0.6875    |          0.110606    |        0.159091  |                 0.0212121 |          0.0484848 |                         1 |                0        |            1.21212  |                 0.382432 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.4 |       58 | unstable_mixed          |         6 |    0.125     |         -0.0333333   |        0.208333  |                 0.275     |          0.241667  |                         1 |                0        |            1.33333  |                 0.391555 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.6 |       86 | stable_rescued          |         1 |    0.0208333 |          0.45        |        0.6       |                 0.05      |          0.15      |                         1 |                0        |            1        |                 0.367879 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.6 |       86 | probabilistic_improved  |         2 |    0.0416667 |          0.325       |        0.4       |                 0.25      |          0.075     |                         1 |                0        |            1.7      |                 0.258151 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.6 |       86 | stable_persistent_wrong |         2 |    0.0416667 |          0.025       |        0.1       |                 0.8       |          0.075     |                         1 |                0        |            1.9      |                 0.242646 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.6 |       86 | stable_regressed        |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.6 |       86 | probabilistic_regressed |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.6 |       86 | stable_correct          |        34 |    0.708333  |          0.0191176   |        0.0529412 |                 0.0117647 |          0.0338235 |                         1 |                0.205882 |            1.87794  |                 0.229092 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LightGBM           |        0.6 |       86 | unstable_mixed          |         9 |    0.1875    |         -0.0277778   |        0.216667  |                 0.222222  |          0.244444  |                         1 |                0.222222 |            2.03889  |                 0.191529 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.2 |       29 | stable_rescued          |         1 |    0.0208333 |          0.4         |        0.5       |                 0.25      |          0.1       |                         1 |                0        |            0.65     |                 0.6091   |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.2 |       29 | probabilistic_improved  |         9 |    0.1875    |          0.244444    |        0.344444  |                 0.238889  |          0.1       |                         1 |                0        |            0.55     |                 0.688668 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.2 |       29 | stable_persistent_wrong |        13 |    0.270833  |         -0.0346154   |        0.123077  |                 0.653846  |          0.157692  |                         1 |                0        |            0.488462 |                 0.714851 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.2 |       29 | stable_regressed        |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.2 |       29 | probabilistic_regressed |         3 |    0.0625    |         -0.266667    |        0.0833333 |                 0.283333  |          0.35      |                         1 |                0        |            0.716667 |                 0.586938 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.2 |       29 | stable_correct          |        10 |    0.208333  |          0.095       |        0.19      |                 0.035     |          0.095     |                         1 |                0        |            0.62     |                 0.632795 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.2 |       29 | unstable_mixed          |        12 |    0.25      |          0.00833333  |        0.225     |                 0.266667  |          0.216667  |                         1 |                0        |            0.65     |                 0.638629 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.4 |       58 | stable_rescued          |         1 |    0.0208333 |          0.45        |        0.5       |                 0         |          0.05      |                         1 |                0        |            1.1      |                 0.42454  |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.4 |       58 | probabilistic_improved  |         1 |    0.0208333 |          0.3         |        0.35      |                 0.3       |          0.05      |                         1 |                0        |            1.35     |                 0.341146 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.4 |       58 | stable_persistent_wrong |         8 |    0.166667  |         -0.0125      |        0.14375   |                 0.6375    |          0.15625   |                         1 |                0        |            1.225    |                 0.426091 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.4 |       58 | stable_regressed        |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.4 |       58 | probabilistic_regressed |         2 |    0.0416667 |         -0.25        |        0.15      |                 0.2       |          0.4       |                         1 |                0        |            1.375    |                 0.331658 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.4 |       58 | stable_correct          |        32 |    0.666667  |          0.115625    |        0.157812  |                 0.028125  |          0.0421875 |                         1 |                0        |            1.21094  |                 0.384768 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.4 |       58 | unstable_mixed          |         4 |    0.0833333 |         -0.0375      |        0.2625    |                 0.2       |          0.3       |                         1 |                0        |            1.3375   |                 0.37418  |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.6 |       86 | stable_rescued          |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.6 |       86 | probabilistic_improved  |         1 |    0.0208333 |          0.2         |        0.3       |                 0.15      |          0.1       |                         1 |                0        |            1.9      |                 0.242646 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.6 |       86 | stable_persistent_wrong |         9 |    0.1875    |         -0.0333333   |        0.1       |                 0.733333  |          0.133333  |                         1 |                0.222222 |            1.88333  |                 0.228561 |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.6 |       86 | stable_regressed        |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |
| label_uniform_to_cbi | label_uniform_random | cbi_lucf_v1      | LogisticRegression |        0.6 |       86 | probabilistic_regressed |         0 |    0         |        nan           |      nan         |               nan         |        nan         |                       nan |              nan        |          nan        |               nan        |

## Persistent residual audit

| classifier         |   fraction |   budget |   n_rows |   n_unique_files |   covered_ge3_left_rate |   blind_or_thin_left_rate |   mean_left_support |   mean_left_density_risk |   mean_p_persistent_wrong |
|:-------------------|-----------:|---------:|---------:|-----------------:|------------------------:|--------------------------:|--------------------:|-------------------------:|--------------------------:|
| LightGBM           |        0.2 |       29 |       11 |               11 |                0        |                         1 |            0.468182 |                 0.731296 |                  0.663636 |
| LightGBM           |        0.4 |       58 |        5 |                5 |                0        |                         1 |            1.25     |                 0.400903 |                  0.68     |
| LightGBM           |        0.6 |       86 |        2 |                2 |                0        |                         1 |            1.9      |                 0.242646 |                  0.8      |
| LogisticRegression |        0.2 |       29 |       13 |               13 |                0        |                         1 |            0.488462 |                 0.714851 |                  0.653846 |
| LogisticRegression |        0.4 |       58 |        8 |                8 |                0        |                         1 |            1.225    |                 0.426091 |                  0.6375   |
| LogisticRegression |        0.6 |       86 |        9 |                9 |                0.222222 |                         1 |            1.88333  |                 0.228561 |                  0.733333 |
| SVM_RBF            |        0.2 |       29 |       13 |               13 |                0        |                         1 |            0.480769 |                 0.717612 |                  0.684615 |
| SVM_RBF            |        0.4 |       58 |        5 |                5 |                0        |                         1 |            1.24     |                 0.410164 |                  0.65     |
| SVM_RBF            |        0.6 |       86 |        7 |                7 |                0.142857 |                         1 |            1.75     |                 0.25344  |                  0.657143 |

## Interpretation boundary

Allowed:

```text
Rescue-like files are enriched in blind/thin left-support regions.
Persistent wrong files include covered-support residuals, motivating feature-space support-gap audit.
Regressions are explicitly monitored as a safety counterweight.
```

Forbidden:

```text
CBI deterministically rescues specific files.
Persistent wrong files prove a physical mechanism.
Regressions can be ignored because the average improves.
```
