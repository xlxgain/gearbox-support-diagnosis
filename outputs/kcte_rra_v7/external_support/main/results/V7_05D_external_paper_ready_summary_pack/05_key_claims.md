# V7_05D external paper-ready summary pack

## Status

```text
V7_EXTERNAL_FRAMEWORK_EVALUATION = READY_FOR_WRITING
Aalto = positive external class/coverage-repair case
Paderborn = coverage-saturation negative control / specificity case
```

## Paper table

| Dataset   | Budget   |   Files |   Random macro-F1 |   Label-uniform macro-F1 |   CBI-LUCF macro-F1 |   Random→LU Δmacro-F1 |   LU→CBI Δmacro-F1 |   Random BSM0 |   LU BSM0 |   CBI BSM0 |   LU→CBI Δdensity-risk | Interpretation                                              |
|:----------|:---------|--------:|------------------:|-------------------------:|--------------------:|----------------------:|-------------------:|--------------:|----------:|-----------:|-----------------------:|:------------------------------------------------------------|
| Aalto     | 20%      |      50 |            0.4161 |                   0.5315 |              0.5114 |                0.1154 |            -0.0201 |        0.7398 |    0.6944 |     0.6914 |               0.0012   | class-imbalance correction; over-compressed repair boundary |
| Aalto     | 40%      |     100 |            0.5712 |                   0.658  |              0.6699 |                0.0868 |             0.0119 |        0.5435 |    0.3991 |     0.3827 |               0.0068   | positive external repair case                               |
| Paderborn | 20%      |     320 |            0.539  |                   0.5547 |              0.5517 |                0.0157 |            -0.003  |        0.0031 |    0      |     0      |               8.02e-07 | coverage-saturation negative control                        |
| Paderborn | 40%      |     640 |            0.5523 |                   0.5503 |              0.5546 |               -0.002  |             0.0042 |        0      |    0      |     0      |               2.69e-18 | coverage-saturation negative control                        |

## Dataset roles

| dataset   | paper_role                                              | status                           | main_evidence                                                                                                                              | how_to_write                                                                                                                                                                                                                                       | do_not_claim                                                                   |
|:----------|:--------------------------------------------------------|:---------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Aalto     | class/health imbalance + coverage-repair positive case  | PASS                             | 20% random→LU Δmacro-F1=0.1154; 40% random→LU Δmacro-F1=0.0868; 40% LU→CBI Δmacro-F1=0.0119; 40% LU→CBI BSM0 reduction=0.0164              | Use as the external dataset where random small-file sampling exposes strong class/health imbalance, label-uniform corrects the dominant bias, and CBI-LUCF further improves the 40% repaired score.                                                | Do not claim CBI improves Aalto at the 20% over-compressed budget.             |
| Paderborn | coverage-saturation negative control / specificity case | PASS_WITH_REFINED_INTERPRETATION | claim_gate_status={'PASS': 5, 'PASS_WITH_REFINED_INTERPRETATION': 1}; 40% LU→CBI Δmacro-F1=0.0042; 40% LU BSM0=0.0000; 40% CBI BSM0=0.0000 | Use as a negative-control boundary case: under label_family4 × condition_id, 20%/40% already saturates metadata coverage, so BSM reads near-zero risk and CBI produces only marginal recovery. Residual errors are covered-but-feature-space-hard. | Do not present Paderborn as strong CBI repair evidence or as a failed dataset. |

## Claim gate

| claim                                                                        | status                           | evidence                                                                                                                                  | caveat                                                                               |
|:-----------------------------------------------------------------------------|:---------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| External framework evaluation is paper-ready                                 | PASS                             | Aalto and Paderborn are assigned distinct external roles: positive class/coverage repair and saturation negative control.                 | This is an external framework validation, not a new SOTA benchmark.                  |
| External stage-level claim gate is available                                 | PASS                             | 05B status counts={'PASS': 7, 'PARTIAL': 2, 'DIRECTIONAL': 2, 'REVIEW': 1}                                                                | 20% cases may be directional or over-compressed; 40% is the cleaner external anchor. |
| Paderborn saturation boundary audit supports negative-control interpretation | PASS_WITH_REFINED_INTERPRETATION | 05C status counts={'PASS': 5, 'PASS_WITH_REFINED_INTERPRETATION': 1}                                                                      | CBI and label-uniform select different files but both remain coverage-saturated.     |
| External datasets should be used for regime-aware generalization             | PASS                             | Aalto shows class/health imbalance correction and 40% CBI repair; Paderborn shows near-zero BSM risk and covered-support residual errors. | Do not flatten the external story into a single average accuracy table.              |

## Main-text narrative

### English

The secondary datasets were not used for retuning or SOTA-style benchmarking. They were used to examine whether the proposed file-level coverage-risk framework remains meaningful across different operating regimes. Aalto reproduced the framework chain under a strong class/health-imbalance regime: random small-file sampling was strongly biased, label-uniform sampling corrected the dominant class prior, and CBI-LUCF further improved the 40% repaired score. Paderborn played the complementary role of a coverage-saturation negative control. Under the dataset-native `label_family4 × condition_id` concept space, label-uniform sampling and CBI-LUCF both covered all 16 concepts at 20%/40% budgets and drove BSM0 and density-risk to near zero. Although CBI-LUCF selected substantially different files, these differences occurred inside an already adequate-support regime, so only marginal recovery was expected. Thus, the external datasets support a regime-aware interpretation: the framework detects and repairs coverage fracture when it exists, but reports low coverage risk and flat intervention response when coverage is genuinely saturated.

### 中文

副数据集不用于重新调参，也不用于 SOTA 式打榜，而是用于检验文件级覆盖风险框架在不同机制区间下是否仍然有意义。Aalto 复现了强类别/健康样本偏置下的完整框架链条：random 小文件采样明显偏置，label-uniform 修正主要类别先验，CBI-LUCF 在 40% 修复后评分上进一步提升。Paderborn 则承担互补角色，是 coverage-saturation negative control。在 dataset-native 的 `label_family4 × condition_id` 概念空间下，label-uniform 和 CBI-LUCF 在 20%/40% 预算下均覆盖全部 16 个概念，使 BSM0 与 density-risk 接近 0。虽然 CBI-LUCF 选择了相当不同的文件，但这种差异发生在已经充分覆盖的区间内，因此只应期待边际修复。副数据集共同支持一种 regime-aware 解释：当 coverage fracture 存在时，框架能够检测并修复；当 coverage 确实饱和时，框架不会虚假报警，也不会伪造干预收益。

## Writing cautions

```text
1. Do not write that CBI-LUCF universally improves every secondary dataset at every budget.
2. Do not call Paderborn a failed external dataset.
3. Do not average Aalto and Paderborn into one undifferentiated external score.
4. Do write that the external datasets validate different regimes of the framework.
5. Do write that Paderborn demonstrates specificity: BSM reads low risk when coverage is genuinely saturated.
```
