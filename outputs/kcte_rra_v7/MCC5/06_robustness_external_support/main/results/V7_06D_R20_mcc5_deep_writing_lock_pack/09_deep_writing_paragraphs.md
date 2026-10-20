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
