# V7_06C MCC5 Deep Tail-floor and BSM-response Audit

This is a no-retrain analysis pack built from V7_06A raw-signal deep stress outputs.

## Purpose

It provides concrete evidence for the Discussion: CBI can repair complete blind spots and improve average deep metrics, while zero-recall tail floors can persist under small-file raw-signal learning.

## Key outputs

- `01_deep_label_zero_recall_map.csv`: label-level tail-floor map.
- `02_deep_concept_bsm_response_map.csv`: concept-level support and correctness map.
- `03_deep_bsm_family_response_rank.csv`: BSM-family response ranking.
- `04_deep_architecture_tail_interaction.csv`: TinyResNet vs TinyCNN average/tail trade-off.
- `05_deep_stress_response_map.csv`: compact map for robustness/discussion writing.
- `07_deep_discussion_evidence_anchors.csv`: concrete Discussion anchors and forbidden extensions.
- `08_deep_claim_boundary_table.csv`: allowed claims and boundaries.

## Boundary

This pack does not implement BSM-guided PINN/GAN/group-DRO and must not be written as a new deep learning method.
