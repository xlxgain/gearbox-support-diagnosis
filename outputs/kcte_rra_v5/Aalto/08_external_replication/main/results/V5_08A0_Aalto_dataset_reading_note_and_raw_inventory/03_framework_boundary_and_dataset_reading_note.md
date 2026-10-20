# V5_08A0_Aalto_dataset_reading_note_and_raw_inventory

Created at: 2026-05-10 21:31:01

## Purpose

Restart Aalto external replication from a clean inventory-only step.

This step only reads Aalto raw CSV headers / small samples and records the folder, label, condition, and candidate signal-column structure. It does **not** create a formal metadata lock, sensor lock, window contract, feature table, split, or model result.

## Framework rule

The framework must be consistent across datasets:

- raw-locked data chain
- file-level diagnosis unit
- protocol ladder
- common-practice window-random baseline
- strictly isolated ordinary file-level evaluation
- small-sample random
- AF2 / coverage-aware same-budget control
- BSM / density / support-risk audit
- train / val / test anti-leakage

Dataset-native parts should be optimized per dataset:

- sensor whitelist
- window length / step
- feature dimension
- feature details
- sampling-rate adaptation
- label / condition definition

## Current step boundary

- no data moved
- no training run
- no feature extraction
- no sensor selection
- no window contract lock
- no split creation
- no test usage

## Next intended steps

1. 08A1 sensor-column audit from this inventory
2. 08A2 train/val-only sensor whitelist lock
3. 08A3 window contract lock
4. 08B metadata / split / window index
5. 08C dataset-native feature extraction
