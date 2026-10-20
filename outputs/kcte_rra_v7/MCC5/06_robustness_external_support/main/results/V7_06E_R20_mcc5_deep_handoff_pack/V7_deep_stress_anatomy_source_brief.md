# V7 Deep Stress Anatomy Handoff Source Brief

> Scope: MCC5 raw-signal TinyCNN/TinyResNet stress-test evidence after V7_06A/06B/06C/06D.

## 1. Status

```text
status=PASS
paper_verdict=PARTIAL_POSITIVE_STRESS_TEST_LOCKED_FOR_WRITING
paper_position=Deep stress anatomy + Discussion evidence anchor; not a new deep method.
created_at=2026-05-20 22:52:41
missing_key_files=0
```

## 2. Source directories

- **06A**: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934`
- **06B**: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06B_R20_mcc5_deep_bsm_anatomy_pack`
- **06C**: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit`
- **06D**: `${ORIGINAL_ROOT}\outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06D_R20_mcc5_deep_writing_lock_pack`

## 3. What this evidence can support

Allowed claims:

1. CBI removes complete blind spots and reduces density-risk under raw-signal TinyCNN/TinyResNet.
2. Average file-level metrics improve directionally under CBI, including file accuracy, macro-F1, balanced accuracy, and wrong-file count.
3. Fixed-budget breadth-density trade-off remains visible: blind-spot repair can coexist with increased lowcov≤1 and reduced support≥3.
4. Zero-recall tail floors remain; G-mean and minimum recall are not solved by CBI or by TinyResNet.
5. BSM-guided supervision is a future outlook only, not a validated method in this paper.

Forbidden claims:

1. Do not claim a new CNN/ResNet method.
2. Do not present the deep experiment as a SOTA neural benchmark.
3. Do not claim CBI fully solves zero-recall or weak-class collapse.
4. Do not claim TinyResNet fixes the tail-recall floor.
5. Do not claim BSM-guided GAN/PINN/group-DRO/contrastive supervision has been implemented or validated.

## 4. Evidence inventory

- Key files indexed: **23**
- Missing key files: **0**

## 5. Key evidence shapes

```json
{
  "summary_shape": [
    6,
    37
  ],
  "tradeoff_shape": [
    4,
    18
  ],
  "zero_run_shape": [
    120,
    10
  ],
  "arch_interaction_shape": [
    3,
    23
  ],
  "stress_map_shape": [
    48,
    19
  ],
  "protocols": [
    "cbi_lucf_v1",
    "label_uniform_random",
    "random_budget"
  ],
  "architectures": [
    "tiny_cnn",
    "tiny_resnet"
  ],
  "n_summary_rows": 6
}
```

## 6. Claim-status summary

| status                       |   n |
|:-----------------------------|----:|
| PASS                         |  37 |
| OBSERVED                     |   4 |
| PARTIAL_POSITIVE_STRESS_TEST |   2 |
| REVIEW                       |   2 |
| PARTIAL                      |   1 |

## 7. Discussion evidence anchors

| anchor_id   |
|:------------|
| D1          |
| D2          |
| D3          |
| D4          |
| D5          |

## 8. Recommended paper use

Use the deep evidence as a compact robustness subsection plus a Discussion bridge:

- Robustness: raw-signal stress-test setup, main result table, breadth-density trade-off, and tail-floor map.
- Discussion: coverage repair and neural representation learning interact nontrivially; BSM may become a future navigation signal for supervision, but this remains outlook only.

## 9. Locked writing paragraphs from 06D

# Deep Stress-Test Writing Lock Paragraphs

## Recommended main-text paragraph: setup

The raw-signal neural experiment was used as an architecture-level stress test rather than as a neural-network benchmark. The same file-level split and the same selected-file protocols were reused for Random, Label-uniform, and CBI, and the formal evaluation was performed after file-level probability aggregation. This design tests whether the coverage-risk pattern remains observable when the classifier no longer relies on the handcrafted C63 feature representation.

## Recommended main-text paragraph: result

Under raw-signal TinyCNN and TinyResNet, CBI eliminated complete blind spots and reduced density-risk relative to Random and Label-uniform controls. This coverage-risk movement was accompanied by directionally consistent improvements in file accuracy, macro-F1, balanced accuracy, and wrong-file count. Therefore, the deep stress test provides partial-positive evidence that the coverage-risk phenomenon is not tied only to the C63 + LightGBM setting.

## Recommended main-text paragraph: anatomy and boundary

The improvement did not imply uniform repair of all reliability dimensions. CBI operated under a fixed-budget breadth-density trade-off: complete blind spots and density-risk decreased, whereas lowcov≤1 increased and support≥3 decreased. In addition, G-mean and minimum recall remained limited by persistent zero-recall labels, especially health and miss_teeth in the label-level stress-response map. TinyResNet improved average metrics over TinyCNN, but did not automatically remove tail-recall failures. The deep results are therefore interpreted as stress-test anatomy rather than a deep-learning method contribution.

## Recommended Discussion bridge

These observations suggest a nontrivial interaction between coverage repair and neural representation learning. Eliminating complete blind spots can improve average file-level reliability, but small-file raw-signal neural training may still leave weak-class reliability floors. This supports a broader implication of the BSM family: beyond serving as an audit metric, it may become a future navigation signal for coverage-risk-aware data selection, group-robust losses, hard-concept thickening, and deficit-guided physical or generative supervision. This latter role is an outlook only and is not validated as a method in the present paper.

## Forbidden wording

- Do not claim that the paper proposes a new CNN/ResNet model.
- Do not claim that CBI fully solves deep zero-recall or weak-class collapse.
- Do not claim that TinyResNet fixes the tail floor.
- Do not claim that BSM-guided GAN, PINN, group-DRO, or contrastive supervision has been validated here.
- Do not use the deep experiment as a SOTA benchmark.

## 10. Next operational step

After this 06E handoff pack is created, rerun or refresh the project-level `V7_99A` all-results handoff so the new 06A–06E deep outputs are included in the global source brief and SQLite.
