# V7_06G Deep R20 Consistency Audit

## Status

```text
status=PASS
n_fail_items=0
n_review_items=0
r20_06a=${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934
r20_06d=${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06D_R20_mcc5_deep_writing_lock_pack
r20_06e=${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06E_R20_mcc5_deep_handoff_pack
```

## Interpretation

R20 changes the repeat count from 10 to 20. It does not change the scientific role of the deep module: it remains a raw-signal neural stress test and Discussion anchor, not a new deep-learning method or a SOTA neural benchmark.

## Claim audit

| claim                                                                            | status   | evidence                                                                                                        | writing_boundary                                                                             |
|:---------------------------------------------------------------------------------|:---------|:----------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|
| R20 06A is a real full run, not smoke.                                           | PASS     | rows=120; repeats=20; arch=2; protocols=3.                                                                      | If this fails, do not promote R20.                                                           |
| R20 06A has no failed run rows.                                                  | PASS     | n_status_fail=0.                                                                                                | All run rows should be PASS.                                                                 |
| R20 06A does not use test rows.                                                  | PASS     | n_test_rows_used_max=0.                                                                                         | Deep remains validation/file-level stress evidence, not test-tuned evidence.                 |
| R20 preserves CBI support-risk repair signal.                                    | PASS     | OK=8/8; metrics=['bsm0', 'density'].                                                                            | This is the main deep robustness claim. If REVIEW, write more cautiously.                    |
| R20 preserves average reliability response sufficiently for stress-test wording. | PASS     | OK=16/16.                                                                                                       | Do not require every neural metric to improve; deep is stress anatomy, not benchmark.        |
| R20 remains a tail-floor boundary analysis rather than a solved-tail claim.      | PASS     | tail_rows=8; status_counts={'OK': 4, 'REVIEW': 4}.                                                              | Even if some tail metrics improve, do not claim zero-recall or weak-class failure is solved. |
| R20 deep writing claim lock has no FAIL rows.                                    | PASS     | n_fail_claim_rows=0.                                                                                            | If FAIL exists, inspect 06D before promotion.                                                |
| R20 has the same scientific role as R10.                                         | PASS     | R20 increases repeats from 10 to 20, but the module remains raw-signal TinyCNN/TinyResNet stress-test evidence. | Do not upgrade wording to SOTA neural benchmark or new deep method.                          |

## R20 vs R10 comparison preview

| architecture   | protocol             | metric       |   r10_value |   r20_value |   delta_r20_minus_r10 |
|:---------------|:---------------------|:-------------|------------:|------------:|----------------------:|
| tiny_cnn       | cbi_lucf_v1          | acc          |   0.547917  |  0.548958   |           0.00104167  |
| tiny_cnn       | cbi_lucf_v1          | balanced_acc |   0.502976  |  0.503869   |           0.000892857 |
| tiny_cnn       | cbi_lucf_v1          | bsm0         |   0         |  0          |           0           |
| tiny_cnn       | cbi_lucf_v1          | density      |   0.311681  |  0.313619   |           0.00193787  |
| tiny_cnn       | cbi_lucf_v1          | gmean        |   0.092989  |  0.113709   |           0.0207199   |
| tiny_cnn       | cbi_lucf_v1          | macro_f1     |   0.486026  |  0.487709   |           0.00168319  |
| tiny_cnn       | cbi_lucf_v1          | min_recall   |   0.0285714 |  0.0428571  |           0.0142857   |
| tiny_cnn       | cbi_lucf_v1          | n_repeats    |  10         | 20          |          10           |
| tiny_cnn       | cbi_lucf_v1          | wrong        |  21.7       | 21.65       |          -0.05        |
| tiny_cnn       | label_uniform_random | acc          |   0.475     |  0.489583   |           0.0145833   |
| tiny_cnn       | label_uniform_random | balanced_acc |   0.42619   |  0.447024   |           0.0208333   |
| tiny_cnn       | label_uniform_random | bsm0         |   0.15625   |  0.155208   |          -0.00104167  |
| tiny_cnn       | label_uniform_random | density      |   0.386256  |  0.386484   |           0.000227483 |
| tiny_cnn       | label_uniform_random | gmean        |   0         |  0          |           0           |
| tiny_cnn       | label_uniform_random | macro_f1     |   0.417803  |  0.428814   |           0.0110119   |
| tiny_cnn       | label_uniform_random | min_recall   |   0         |  0          |           0           |
| tiny_cnn       | label_uniform_random | n_repeats    |  10         | 20          |          10           |
| tiny_cnn       | label_uniform_random | wrong        |  25.2       | 24.5        |          -0.7         |
| tiny_cnn       | random_budget        | acc          |   0.460417  |  0.479167   |           0.01875     |
| tiny_cnn       | random_budget        | balanced_acc |   0.425595  |  0.436905   |           0.0113095   |
| tiny_cnn       | random_budget        | bsm0         |   0.239583  |  0.227083   |          -0.0125      |
| tiny_cnn       | random_budget        | density      |   0.410651  |  0.406789   |          -0.00386186  |
| tiny_cnn       | random_budget        | gmean        |   0.0840365 |  0.0420183  |          -0.0420183   |
| tiny_cnn       | random_budget        | macro_f1     |   0.408681  |  0.417343   |           0.00866157  |
| tiny_cnn       | random_budget        | min_recall   |   0.0428571 |  0.0214286  |          -0.0214286   |
| tiny_cnn       | random_budget        | n_repeats    |  10         | 20          |          10           |
| tiny_cnn       | random_budget        | wrong        |  25.9       | 25          |          -0.9         |
| tiny_resnet    | cbi_lucf_v1          | acc          |   0.602083  |  0.598958   |          -0.003125    |
| tiny_resnet    | cbi_lucf_v1          | balanced_acc |   0.556548  |  0.552679   |          -0.00386905  |
| tiny_resnet    | cbi_lucf_v1          | bsm0         |   0         |  0          |           0           |
| tiny_resnet    | cbi_lucf_v1          | density      |   0.311681  |  0.313619   |           0.00193787  |
| tiny_resnet    | cbi_lucf_v1          | gmean        |   0         |  0.0223373  |           0.0223373   |
| tiny_resnet    | cbi_lucf_v1          | macro_f1     |   0.53447   |  0.532233   |          -0.00223767  |
| tiny_resnet    | cbi_lucf_v1          | min_recall   |   0         |  0.00714286 |           0.00714286  |
| tiny_resnet    | cbi_lucf_v1          | n_repeats    |  10         | 20          |          10           |
| tiny_resnet    | cbi_lucf_v1          | wrong        |  19.1       | 19.25       |           0.15        |
| tiny_resnet    | label_uniform_random | acc          |   0.539583  |  0.538542   |          -0.00104167  |
| tiny_resnet    | label_uniform_random | balanced_acc |   0.491071  |  0.487798   |          -0.00327381  |
| tiny_resnet    | label_uniform_random | bsm0         |   0.15625   |  0.155208   |          -0.00104167  |
| tiny_resnet    | label_uniform_random | density      |   0.386256  |  0.386484   |           0.000227483 |
| tiny_resnet    | label_uniform_random | gmean        |   0         |  0.0482984  |           0.0482984   |
| tiny_resnet    | label_uniform_random | macro_f1     |   0.482466  |  0.48069    |          -0.00177651  |
| tiny_resnet    | label_uniform_random | min_recall   |   0         |  0.0238095  |           0.0238095   |
| tiny_resnet    | label_uniform_random | n_repeats    |  10         | 20          |          10           |
| tiny_resnet    | label_uniform_random | wrong        |  22.1       | 22.15       |           0.05        |
| tiny_resnet    | random_budget        | acc          |   0.522917  |  0.53125    |           0.00833333  |
| tiny_resnet    | random_budget        | balanced_acc |   0.472024  |  0.475595   |           0.00357143  |
| tiny_resnet    | random_budget        | bsm0         |   0.239583  |  0.227083   |          -0.0125      |
| tiny_resnet    | random_budget        | density      |   0.410651  |  0.406789   |          -0.00386186  |
| tiny_resnet    | random_budget        | gmean        |   0.0390795 |  0.0425088  |           0.00342933  |
| tiny_resnet    | random_budget        | macro_f1     |   0.464192  |  0.467841   |           0.00364835  |
| tiny_resnet    | random_budget        | min_recall   |   0.0142857 |  0.0142857  |           0           |
| tiny_resnet    | random_budget        | n_repeats    |  10         | 20          |          10           |
| tiny_resnet    | random_budget        | wrong        |  22.9       | 22.5        |          -0.4         |

## R20 CBI directional deltas

| architecture   | baseline             | metric       |   baseline_value |   cbi_value |   delta_cbi_minus_baseline | desired_direction   | direction_status   |
|:---------------|:---------------------|:-------------|-----------------:|------------:|---------------------------:|:--------------------|:-------------------|
| tiny_cnn       | random_budget        | acc          |        0.479167  |  0.548958   |                 0.0697917  | up                  | OK                 |
| tiny_cnn       | random_budget        | macro_f1     |        0.417343  |  0.487709   |                 0.0703666  | up                  | OK                 |
| tiny_cnn       | random_budget        | balanced_acc |        0.436905  |  0.503869   |                 0.0669643  | up                  | OK                 |
| tiny_cnn       | random_budget        | gmean        |        0.0420183 |  0.113709   |                 0.0716905  | up                  | OK                 |
| tiny_cnn       | random_budget        | min_recall   |        0.0214286 |  0.0428571  |                 0.0214286  | up                  | OK                 |
| tiny_cnn       | random_budget        | wrong        |       25         | 21.65       |                -3.35       | down                | OK                 |
| tiny_cnn       | random_budget        | bsm0         |        0.227083  |  0          |                -0.227083   | down                | OK                 |
| tiny_cnn       | random_budget        | lowcov_le1   |        0.59375   |  0.766667   |                 0.172917   | down                | REVIEW             |
| tiny_cnn       | random_budget        | support_ge3  |        0.114583  |  0          |                -0.114583   | up                  | REVIEW             |
| tiny_cnn       | random_budget        | density      |        0.406789  |  0.313619   |                -0.0931703  | down                | OK                 |
| tiny_cnn       | label_uniform_random | acc          |        0.489583  |  0.548958   |                 0.059375   | up                  | OK                 |
| tiny_cnn       | label_uniform_random | macro_f1     |        0.428814  |  0.487709   |                 0.0588947  | up                  | OK                 |
| tiny_cnn       | label_uniform_random | balanced_acc |        0.447024  |  0.503869   |                 0.0568452  | up                  | OK                 |
| tiny_cnn       | label_uniform_random | gmean        |        0         |  0.113709   |                 0.113709   | up                  | OK                 |
| tiny_cnn       | label_uniform_random | min_recall   |        0         |  0.0428571  |                 0.0428571  | up                  | OK                 |
| tiny_cnn       | label_uniform_random | wrong        |       24.5       | 21.65       |                -2.85       | down                | OK                 |
| tiny_cnn       | label_uniform_random | bsm0         |        0.155208  |  0          |                -0.155208   | down                | OK                 |
| tiny_cnn       | label_uniform_random | lowcov_le1   |        0.683333  |  0.766667   |                 0.0833333  | down                | REVIEW             |
| tiny_cnn       | label_uniform_random | support_ge3  |        0.0666667 |  0          |                -0.0666667  | up                  | REVIEW             |
| tiny_cnn       | label_uniform_random | density      |        0.386484  |  0.313619   |                -0.0728646  | down                | OK                 |
| tiny_resnet    | random_budget        | acc          |        0.53125   |  0.598958   |                 0.0677083  | up                  | OK                 |
| tiny_resnet    | random_budget        | macro_f1     |        0.467841  |  0.532233   |                 0.0643919  | up                  | OK                 |
| tiny_resnet    | random_budget        | balanced_acc |        0.475595  |  0.552679   |                 0.0770833  | up                  | OK                 |
| tiny_resnet    | random_budget        | gmean        |        0.0425088 |  0.0223373  |                -0.0201716  | up                  | REVIEW             |
| tiny_resnet    | random_budget        | min_recall   |        0.0142857 |  0.00714286 |                -0.00714286 | up                  | REVIEW             |
| tiny_resnet    | random_budget        | wrong        |       22.5       | 19.25       |                -3.25       | down                | OK                 |
| tiny_resnet    | random_budget        | bsm0         |        0.227083  |  0          |                -0.227083   | down                | OK                 |
| tiny_resnet    | random_budget        | lowcov_le1   |        0.59375   |  0.766667   |                 0.172917   | down                | REVIEW             |
| tiny_resnet    | random_budget        | support_ge3  |        0.114583  |  0          |                -0.114583   | up                  | REVIEW             |
| tiny_resnet    | random_budget        | density      |        0.406789  |  0.313619   |                -0.0931703  | down                | OK                 |
| tiny_resnet    | label_uniform_random | acc          |        0.538542  |  0.598958   |                 0.0604167  | up                  | OK                 |
| tiny_resnet    | label_uniform_random | macro_f1     |        0.48069   |  0.532233   |                 0.051543   | up                  | OK                 |
| tiny_resnet    | label_uniform_random | balanced_acc |        0.487798  |  0.552679   |                 0.064881   | up                  | OK                 |
| tiny_resnet    | label_uniform_random | gmean        |        0.0482984 |  0.0223373  |                -0.0259612  | up                  | REVIEW             |
| tiny_resnet    | label_uniform_random | min_recall   |        0.0238095 |  0.00714286 |                -0.0166667  | up                  | REVIEW             |
| tiny_resnet    | label_uniform_random | wrong        |       22.15      | 19.25       |                -2.9        | down                | OK                 |
| tiny_resnet    | label_uniform_random | bsm0         |        0.155208  |  0          |                -0.155208   | down                | OK                 |
| tiny_resnet    | label_uniform_random | lowcov_le1   |        0.683333  |  0.766667   |                 0.0833333  | down                | REVIEW             |
| tiny_resnet    | label_uniform_random | support_ge3  |        0.0666667 |  0          |                -0.0666667  | up                  | REVIEW             |
| tiny_resnet    | label_uniform_random | density      |        0.386484  |  0.313619   |                -0.0728646  | down                | OK                 |

## Results / Discussion lead-in

| anchor_id             | location                             | status   | cn_text                                                                                                                                 | en_text                                                                                                                                                                                                                                                                                                                             |
|:----------------------|:-------------------------------------|:---------|:----------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Deep-R20-Lead-1       | Results 5.5 opening                  | READY    | 为检验覆盖风险现象是否依赖 C63 手工特征和浅层分类器，我们进一步在 raw-signal neural setting 下进行压力测试。该实验不作为深度模型排行榜，而用于检查 CBI 对 blind-support 与 density-risk 的影响是否仍可观察。 | To examine whether the observed coverage-risk behavior is tied to handcrafted C63 features and shallow classifiers, we further conducted a raw-signal neural stress test. This experiment is not intended as a neural benchmark, but as a check of whether CBI-induced changes in blind support and density-risk remain observable. |
| Deep-R20-Lead-2       | Results 5.5 to Discussion transition | READY    | R20 结果的作用不是把深度学习问题写成已解决，而是提供一个后文 Discussion 的实证引子：coverage repair 能改善支持暴露与平均可靠性，但小文件 raw-signal neural learning 仍可能受弱类召回地板限制。           | The purpose of the R20 result is not to claim that the neural learning problem is solved. Instead, it provides an evidence-based bridge to the Discussion: coverage repair improves support exposure and average reliability, whereas small-file raw-signal neural learning may still be limited by weak-class recall floors.       |
| Deep-R20-Discussion-1 | Discussion future outlook            | READY    | 这也提示 BSM 的潜在扩展角色：它不仅可以作为事后审计指标，还可能在未来作为 group-robust loss、hard-concept thickening 或物理/生成式补强的导航信号；但这些属于展望，本研究并未验证相应深度监督方法。               | This also suggests a possible future role for BSM: beyond post-hoc auditing, it may serve as a navigation signal for group-robust losses, hard-concept thickening, or physics/generative reinforcement. These directions remain outlook only and are not validated as deep-supervision methods in this study.                       |
