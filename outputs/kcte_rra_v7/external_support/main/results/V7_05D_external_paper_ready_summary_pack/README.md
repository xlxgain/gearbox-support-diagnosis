# V7_05D_external_paper_ready_summary_pack

## 做什么

本步骤不重跑模型、不重新计算底层指标。它读取：

```text
V7_05B external framework evaluation pack
V7_05C Paderborn saturation boundary audit
```

然后生成副数据集章节主文可用的精简表、图和 key claims。

## 输出

```text
01_external_stage_compact_table.csv
02_external_paper_table.csv
03_external_dataset_role_summary.csv
04_external_combined_claim_gate.csv
05_key_claims.md
fig_EXT3_macro_f1_chain.png
fig_EXT4_bsm0_chain.png
fig_EXT5_density_risk_chain.png
```

## Claim gate

| claim                                                                        | status                           | evidence                                                                                                                                  | caveat                                                                               |
|:-----------------------------------------------------------------------------|:---------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| External framework evaluation is paper-ready                                 | PASS                             | Aalto and Paderborn are assigned distinct external roles: positive class/coverage repair and saturation negative control.                 | This is an external framework validation, not a new SOTA benchmark.                  |
| External stage-level claim gate is available                                 | PASS                             | 05B status counts={'PASS': 7, 'PARTIAL': 2, 'DIRECTIONAL': 2, 'REVIEW': 1}                                                                | 20% cases may be directional or over-compressed; 40% is the cleaner external anchor. |
| Paderborn saturation boundary audit supports negative-control interpretation | PASS_WITH_REFINED_INTERPRETATION | 05C status counts={'PASS': 5, 'PASS_WITH_REFINED_INTERPRETATION': 1}                                                                      | CBI and label-uniform select different files but both remain coverage-saturated.     |
| External datasets should be used for regime-aware generalization             | PASS                             | Aalto shows class/health imbalance correction and 40% CBI repair; Paderborn shows near-zero BSM risk and covered-support residual errors. | Do not flatten the external story into a single average accuracy table.              |
