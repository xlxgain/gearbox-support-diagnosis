# V7_02B_mcc5_bsm_negative_controls_from_03B

## 做什么

本步骤不重新训练模型。它读取 03B same-budget selector comparison 的 selected files 和 file-level predictions，重新计算多种 concept definition 下的 BSM 支持结构，并比较这些 BSM 对 wrong file 的解释力。

核心问题：

```text
full label-speed-load BSM 是否强于 label-only / condition-only / partial concept / placebo？
BSM 是否只是 class imbalance 或 condition imbalance 的换皮？
```

## 输入

```text
source_03B_out_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel
feature_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv
split_csv = ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv
```

## Concept controls

```text
label_only
condition_only_speed_load
label_speed
label_load
full_label_speed_load
placebo_preserve_full_distribution
placebo_random_groups
```

## 输出

```text
01_negative_control_file_bank.csv
02_negative_control_association_summary.csv
03_negative_control_bucket_summary.csv
04_negative_control_concept_ranking.csv
05_full_vs_control_delta.csv
run_manifest.json
README.md
output_hashes.csv
```

## 判断标准

```text
如果 full_label_speed_load 在 baseline selectors 下的 AUC / density Spearman / wrong gap 高于 label-only、condition-only 和 placebo，
则说明 BSM 捕获的是 label-condition coverage fracture，而不是普通类别不平衡或工况不平衡。
```

## Ranking preview

```text
                      concept_type concept_family         classifier  fraction  budget  association_composite_z  rank_within_classifier_budget  auc_density_a1p0_predict_wrong_mean_over_baselines  spearman_density_a1p0_vs_wrong_mean_over_baselines
             full_label_speed_load           real           LightGBM       0.2      29                 5.700385                            1.0                                            0.756910                                            0.492493
                       label_speed           real           LightGBM       0.2      29                 5.698734                            2.0                                            0.763721                                            0.481617
                        label_only           real           LightGBM       0.2      29                 2.425292                            3.0                                            0.658497                                            0.285766
                        label_load           real           LightGBM       0.2      29                 1.973551                            4.0                                            0.679954                                            0.321508
placebo_preserve_full_distribution        placebo           LightGBM       0.2      29                -6.160044                            5.0                                            0.499434                                           -0.001131
             placebo_random_groups        placebo           LightGBM       0.2      29                -6.228235                            6.0                                            0.497164                                           -0.005453
         condition_only_speed_load           real           LightGBM       0.2      29                      NaN                            NaN                                            0.528858                                            0.044217
                       label_speed           real           LightGBM       0.4      58                 6.531120                            1.0                                            0.701393                                            0.339044
             full_label_speed_load           real           LightGBM       0.4      58                 5.638491                            2.0                                            0.712754                                            0.370000
                        label_load           real           LightGBM       0.4      58                 0.870890                            3.0                                            0.615240                                            0.192998
                        label_only           real           LightGBM       0.4      58                 0.011160                            4.0                                            0.561755                                            0.097950
             placebo_random_groups        placebo           LightGBM       0.4      58                -5.779610                            5.0                                            0.504169                                            0.006942
placebo_preserve_full_distribution        placebo           LightGBM       0.4      58                -5.786734                            6.0                                            0.503337                                            0.005660
         condition_only_speed_load           real           LightGBM       0.4      58                      NaN                            NaN                                            0.551995                                            0.090280
                       label_speed           real           LightGBM       0.6      86                 4.746171                            1.0                                            0.647692                                            0.223550
             full_label_speed_load           real           LightGBM       0.6      86                 4.620460                            2.0                                            0.686037                                            0.286592
                        label_only           real           LightGBM       0.6      86                 3.442881                            3.0                                            0.595009                                            0.143243
                        label_load           real           LightGBM       0.6      86                 1.811611                            4.0                                            0.615046                                            0.174164
placebo_preserve_full_distribution        placebo           LightGBM       0.6      86                -5.797427                            5.0                                            0.500582                                            0.000661
             placebo_random_groups        placebo           LightGBM       0.6      86                -5.976620                            6.0                                            0.497283                                           -0.003835
         condition_only_speed_load           real           LightGBM       0.6      86                      NaN                            NaN                                            0.515434                                            0.014816
             full_label_speed_load           real LogisticRegression       0.2      29                 6.301141                            1.0                                            0.738273                                            0.456826
                       label_speed           real LogisticRegression       0.2      29                 5.846941                            2.0                                            0.738676                                            0.435882
                        label_only           real LogisticRegression       0.2      29                 1.544231                            3.0                                            0.610213                                            0.198229
                        label_load           real LogisticRegression       0.2      29                 1.222041                            4.0                                            0.644126                                            0.257624
placebo_preserve_full_distribution        placebo LogisticRegression       0.2      29                -5.998651                            5.0                                            0.501527                                            0.003009
             placebo_random_groups        placebo LogisticRegression       0.2      29                -6.090011                            6.0                                            0.499930                                           -0.000129
         condition_only_speed_load           real LogisticRegression       0.2      29                      NaN                            NaN                                            0.529932                                            0.049011
                       label_speed           real LogisticRegression       0.4      58                 6.113789                            1.0                                            0.652433                                            0.259597
             full_label_speed_load           real LogisticRegression       0.4      58                 5.927238                            2.0                                            0.673143                                            0.304745
                        label_load           real LogisticRegression       0.4      58                 0.359158                            3.0                                            0.551966                                            0.088111
                        label_only           real LogisticRegression       0.4      58                -2.263272                            4.0                                            0.482965                                           -0.034556
             placebo_random_groups        placebo LogisticRegression       0.4      58                -4.847849                            5.0                                            0.501346                                            0.002030
placebo_preserve_full_distribution        placebo LogisticRegression       0.4      58                -5.006819                            6.0                                            0.498704                                           -0.002281
         condition_only_speed_load           real LogisticRegression       0.4      58                      NaN                            NaN                                            0.552489                                            0.089349
             full_label_speed_load           real LogisticRegression       0.6      86                 5.847925                            1.0                                            0.617827                                            0.191512
                       label_speed           real LogisticRegression       0.6      86                 5.050742                            2.0                                            0.578662                                            0.125395
                        label_only           real LogisticRegression       0.6      86                 0.857805                            3.0                                            0.497854                                           -0.006355
                        label_load           real LogisticRegression       0.6      86                -1.833026                            4.0                                            0.511688                                            0.019149
             placebo_random_groups        placebo LogisticRegression       0.6      86                -4.192930                            5.0                                            0.501110                                            0.001626
placebo_preserve_full_distribution        placebo LogisticRegression       0.6      86                -4.504491                            6.0                                            0.498011                                           -0.003289
         condition_only_speed_load           real LogisticRegression       0.6      86                      NaN                            NaN                                            0.515330                                            0.018786
                       label_speed           real            SVM_RBF       0.2      29                 5.637413                            1.0                                            0.754942                                            0.465684
             full_label_speed_load           real            SVM_RBF       0.2      29                 5.611731                            2.0                                            0.749089                                            0.477697
                        label_only           real            SVM_RBF       0.2      29                 2.748316                            3.0                                            0.662193                                            0.292732
                        label_load           real            SVM_RBF       0.2      29                 1.949477                            4.0                                            0.674531                                            0.311848
             placebo_random_groups        placebo            SVM_RBF       0.2      29                -6.042535                            5.0                                            0.499250                                           -0.001433
placebo_preserve_full_distribution        placebo            SVM_RBF       0.2      29                -6.089262                            6.0                                            0.498099                                           -0.003730
         condition_only_speed_load           real            SVM_RBF       0.2      29                      NaN                            NaN                                            0.524049                                            0.039772
                       label_speed           real            SVM_RBF       0.4      58                 5.735691                            1.0                                            0.680290                                            0.301120
             full_label_speed_load           real            SVM_RBF       0.4      58                 5.347376                            2.0                                            0.701233                                            0.347062
                        label_load           real            SVM_RBF       0.4      58                 1.997534                            3.0                                            0.623002                                            0.204374
                        label_only           real            SVM_RBF       0.4      58                 0.908149                            4.0                                            0.571393                                            0.114685
             placebo_random_groups        placebo            SVM_RBF       0.4      58                -5.772209                            5.0                                            0.509341                                            0.015737
placebo_preserve_full_distribution        placebo            SVM_RBF       0.4      58                -6.165163                            6.0                                            0.501609                                            0.002635
         condition_only_speed_load           real            SVM_RBF       0.4      58                      NaN                            NaN                                            0.536920                                            0.063987
                       label_speed           real            SVM_RBF       0.6      86                 4.554298                            1.0                                            0.648820                                            0.225330
                        label_only           real            SVM_RBF       0.6      86                 4.065547                            2.0                                            0.606570                                            0.162886
             full_label_speed_load           real            SVM_RBF       0.6      86                 3.865754                            3.0                                            0.672675                                            0.267095
                        label_load           real            SVM_RBF       0.6      86                 2.400724                            4.0                                            0.620281                                            0.181654
```

## Full-vs-control delta preview

```text
             concept_type concept_family                  selector         classifier  fraction  budget  full_minus_control_bsm0_wrong_gap  full_minus_control_spearman_density_a1p0_vs_wrong  full_minus_control_auc_density_a1p0_predict_wrong
condition_only_speed_load           real               cbi_lucf_v1           LightGBM       0.2      29                                NaN                                           0.352690                                           0.172117
condition_only_speed_load           real               cbi_lucf_v1           LightGBM       0.4      58                                NaN                                           0.127616                                           0.064961
condition_only_speed_load           real               cbi_lucf_v1           LightGBM       0.6      86                                NaN                                          -0.110457                                          -0.055161
condition_only_speed_load           real               cbi_lucf_v1 LogisticRegression       0.2      29                                NaN                                           0.311081                                           0.149833
condition_only_speed_load           real               cbi_lucf_v1 LogisticRegression       0.4      58                                NaN                                           0.143196                                           0.072025
condition_only_speed_load           real               cbi_lucf_v1 LogisticRegression       0.6      86                                NaN                                          -0.141531                                          -0.062758
condition_only_speed_load           real               cbi_lucf_v1            SVM_RBF       0.2      29                                NaN                                           0.346053                                           0.168328
condition_only_speed_load           real               cbi_lucf_v1            SVM_RBF       0.4      58                                NaN                                           0.163293                                           0.079407
condition_only_speed_load           real               cbi_lucf_v1            SVM_RBF       0.6      86                                NaN                                           0.052347                                           0.024454
condition_only_speed_load           real condition_balanced_random           LightGBM       0.2      29                                NaN                                           0.541588                                           0.273825
condition_only_speed_load           real condition_balanced_random           LightGBM       0.4      58                                NaN                                           0.322139                                           0.191860
condition_only_speed_load           real condition_balanced_random           LightGBM       0.6      86                                NaN                                           0.429085                                           0.261406
condition_only_speed_load           real condition_balanced_random LogisticRegression       0.2      29                                NaN                                           0.491058                                           0.251357
condition_only_speed_load           real condition_balanced_random LogisticRegression       0.4      58                                NaN                                           0.274090                                           0.159780
condition_only_speed_load           real condition_balanced_random LogisticRegression       0.6      86                                NaN                                           0.306503                                           0.179179
condition_only_speed_load           real condition_balanced_random            SVM_RBF       0.2      29                                NaN                                           0.500739                                           0.257695
condition_only_speed_load           real condition_balanced_random            SVM_RBF       0.4      58                                NaN                                           0.319639                                           0.190825
condition_only_speed_load           real condition_balanced_random            SVM_RBF       0.6      86                                NaN                                           0.400220                                           0.246251
condition_only_speed_load           real      label_uniform_random           LightGBM       0.2      29                                NaN                                           0.332294                                           0.164558
condition_only_speed_load           real      label_uniform_random           LightGBM       0.4      58                                NaN                                           0.234462                                           0.128978
condition_only_speed_load           real      label_uniform_random           LightGBM       0.6      86                                NaN                                           0.098702                                           0.064245
condition_only_speed_load           real      label_uniform_random LogisticRegression       0.2      29                                NaN                                           0.317070                                           0.157332
condition_only_speed_load           real      label_uniform_random LogisticRegression       0.4      58                                NaN                                           0.176060                                           0.093091
condition_only_speed_load           real      label_uniform_random LogisticRegression       0.6      86                                NaN                                           0.098722                                           0.060005
condition_only_speed_load           real      label_uniform_random            SVM_RBF       0.2      29                                NaN                                           0.335639                                           0.167691
condition_only_speed_load           real      label_uniform_random            SVM_RBF       0.4      58                                NaN                                           0.222577                                           0.124801
condition_only_speed_load           real      label_uniform_random            SVM_RBF       0.6      86                                NaN                                           0.136750                                           0.090311
condition_only_speed_load           real             random_budget           LightGBM       0.2      29                                NaN                                           0.470944                                           0.245773
condition_only_speed_load           real             random_budget           LightGBM       0.4      58                                NaN                                           0.282558                                           0.161439
condition_only_speed_load           real             random_budget           LightGBM       0.6      86                                NaN                                           0.287541                                           0.186160
condition_only_speed_load           real             random_budget LogisticRegression       0.2      29                                NaN                                           0.415318                                           0.216333
condition_only_speed_load           real             random_budget LogisticRegression       0.4      58                                NaN                                           0.196038                                           0.109092
condition_only_speed_load           real             random_budget LogisticRegression       0.6      86                                NaN                                           0.112952                                           0.068309
condition_only_speed_load           real             random_budget            SVM_RBF       0.2      29                                NaN                                           0.477397                                           0.249734
condition_only_speed_load           real             random_budget            SVM_RBF       0.4      58                                NaN                                           0.307007                                           0.177312
condition_only_speed_load           real             random_budget            SVM_RBF       0.6      86                                NaN                                           0.249472                                           0.158264
               label_load           real               cbi_lucf_v1           LightGBM       0.2      29                          -0.056190                                           0.149948                                           0.068543
               label_load           real               cbi_lucf_v1           LightGBM       0.4      58                                NaN                                           0.141432                                           0.073249
               label_load           real               cbi_lucf_v1           LightGBM       0.6      86                                NaN                                           0.004163                                           0.013343
               label_load           real               cbi_lucf_v1 LogisticRegression       0.2      29                          -0.052221                                           0.136308                                           0.061841
               label_load           real               cbi_lucf_v1 LogisticRegression       0.4      58                                NaN                                           0.191389                                           0.100576
               label_load           real               cbi_lucf_v1 LogisticRegression       0.6      86                                NaN                                          -0.034993                                          -0.004921
               label_load           real               cbi_lucf_v1            SVM_RBF       0.2      29                          -0.092911                                           0.132718                                           0.059550
               label_load           real               cbi_lucf_v1            SVM_RBF       0.4      58                                NaN                                           0.149089                                           0.070758
               label_load           real               cbi_lucf_v1            SVM_RBF       0.6      86                                NaN                                           0.013095                                           0.002373
               label_load           real condition_balanced_random           LightGBM       0.2      29                           0.128398                                           0.133991                                           0.055391
               label_load           real condition_balanced_random           LightGBM       0.4      58                           0.201482                                           0.157611                                           0.085629
               label_load           real condition_balanced_random           LightGBM       0.6      86                          -0.041301                                           0.073829                                           0.041958
               label_load           real condition_balanced_random LogisticRegression       0.2      29                           0.147137                                           0.202345                                           0.094884
               label_load           real condition_balanced_random LogisticRegression       0.4      58                           0.147448                                           0.221522                                           0.125507
               label_load           real condition_balanced_random LogisticRegression       0.6      86                           0.090068                                           0.139473                                           0.083241
               label_load           real condition_balanced_random            SVM_RBF       0.2      29                           0.123490                                           0.141532                                           0.059933
               label_load           real condition_balanced_random            SVM_RBF       0.4      58                           0.146212                                           0.134573                                           0.072943
               label_load           real condition_balanced_random            SVM_RBF       0.6      86                          -0.107741                                           0.072222                                           0.041770
               label_load           real      label_uniform_random           LightGBM       0.2      29                           0.146375                                           0.248061                                           0.121420
               label_load           real      label_uniform_random           LightGBM       0.4      58                                NaN                                           0.254481                                           0.142648
               label_load           real      label_uniform_random           LightGBM       0.6      86                                NaN                                           0.155642                                           0.104901
               label_load           real      label_uniform_random LogisticRegression       0.2      29                           0.186574                                           0.243841                                           0.119945
               label_load           real      label_uniform_random LogisticRegression       0.4      58                                NaN                                           0.240826                                           0.133479
               label_load           real      label_uniform_random LogisticRegression       0.6      86                                NaN                                           0.223854                                           0.140993
```
