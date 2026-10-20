# V7_05B_external_framework_evaluation_pack

## 做什么

读取 V7_05A 外部实验结果，把外部数据集重新整理成完整框架评价：

```text
R1 窗口级评价
R2 文件级评价
R3 小样本评分：random_budget / label_uniform_random
R4 修复后评分：cbi_lucf_v1
```

## 输入

```text
source_05A_dir = ${ORIGINAL_ROOT}\outputs\kcte_rra_v7\external_support\main\results\V7_05A_external_crossplatform_cbi_2budget_3clf
datasets = ['Aalto', 'Paderborn']
```

## 输出

```text
01_window_level_score_by_selector.csv
02_file_level_score_by_selector.csv
03_framework_stage_score.csv
04_random_to_labeluniform_delta_summary.csv
05_labeluniform_to_cbi_repair_delta_summary.csv
06_framework_delta_overview.csv
07_external_framework_claim_gate.csv
08_key_claims.md
fig_EXT1_stage_macro_f1.png
fig_EXT2_framework_delta_macro_f1.png
```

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
