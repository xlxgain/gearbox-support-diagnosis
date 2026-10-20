# Code and evidence roles

`src/kcte_rra_v7/common` retains the actual V7 BSM, CBI and evaluation libraries.
The V5 AF2 lineage, V7 CBI-LUCF and coverage-first variants are not merged.
`src/kcte_rra_v5` contains upstream historical preparation; the two V6 metadata
bridge programs retain their own V6 feature-contract import. This V6 module is
not used to replace the formal V7 selector.

The actual R20 execution source is the five files in `_r20_patched`, referenced
by the successful `06F...full_then_downstream_v4` manifest. The unpatched 06A and
06J are preserved as separate dependencies/evidence. An early failed upgrade
runner is not the execution authority for R20 FULL.

`gearbox_support` is new public infrastructure. `runtime.py` creates a new run
root, copies code and small metadata into it, and normalizes only filesystem
string constants (separators, source-directory case, configured external C63
paths). It logs every adapted constant and before/after source hash. The original
candidate scripts are never rewritten by a run; seeds, algorithms, hyperparameters
and metric code are preserved. Classical workers run with one job/thread for
local resource control; this is disclosed rather than called byte-identical
historical orchestration. Full model settings come from the original scripts.

Input feature hashes are checked before execution. Run tags cannot contain path
traversal, and existing run directories are rejected. Nothing mounts the original
workspace into a writable output tree. Historical `outputs/` are evidence only;
all supported wrapper execution outputs live under ignored `runs/`.

`offline.py` independently computes metric arithmetic with sklearn/NumPy. It
does not use model fitting, hidden representations or test labels for selection.
Labels in saved validation predictions are used exclusively for offline scoring.

## Provenance after public redaction

332 initial candidate text files contained local workspace roots. Public copies
replace those roots with `${ORIGINAL_ROOT}` / `${CANDIDATE_ROOT}`; numeric fields
are unchanged. `provenance/source_mapping_sha256.csv` retains each original SHA256,
the current public SHA256 and the transformation. A private phase-one snapshot
exists only under ignored `.local/`; it is not part of Git. Root redaction is
not a claim that old commands can execute unchanged.

Original-source identity and public-copy identity are distinct. Updated hashes
are not substituted into historical manifests as if the original execution had
used redacted files. Compact evidence tables retain their separate source hashes
and explicit column-projection provenance.
