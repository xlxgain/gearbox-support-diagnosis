# Pre-release self-review

Status: **reviewable candidate with disclosed limits; not published**.

| Question | Evidence / outcome |
|---|---|
| Can a new researcher understand the structure? | English README, Chinese usage, architecture, dataset and status documents supplied |
| Are install/check commands executable? | Wheel build and isolated-target editable install/import passed; 19 unit tests passed; fresh dependency environment not installed |
| Does import require original research source? | Independent exported checkout passed imports/tests/offline rebuild without original source on PYTHONPATH; existing dependency interpreter reused |
| Do lightweight checks work without large datasets? | Yes: unit suite, metadata/split checks, offline numeric reconstruction and original statistics/plot scripts |
| Are external data and safe outputs supported? | Hash-checked external C63 inputs; fresh candidate/runs roots; traversal/symlink/reuse rejected; no writable input mounts |
| Are paper statistics actually reconstructed? | Nine independent numerical checks plus 10 original-script table comparisons passed; six original-named plots rendered |
| Are capability claims evidence-based? | SAVED, OFFLINE_PASS, REAL_SMOKE_PASS and FULL_NOT_RUN distinguished; final paper numbering not guessed |
| Are large/private payloads excluded? | Git-eligible payload scan, machine-root redaction and source/public hashes; .local/runs/environments/build artifacts excluded |
| Is provenance complete? | 937 historical files mapped; 92 original Python files remain byte-identical; two compact extractions carry original hashes and transformation; generated payload inventory supplied |
| Are scientific disputes accurately preserved? | Aalto acc3/acc4/acc1 baseline unchanged; Aalto selection, 04E and 06J/R20 open; FULL embedding source and 59.0% joint criterion unverified |

## Actual runtime checks

The restricted real-data MCC5 smoke used the exact historical C63 hash, one
budget, one repeat, LightGBM and explicit CBI-LUCF / Label-uniform selectors.
Both task metrics exactly matched the corresponding historical seed rows. The
entire 20-repeat experiment was not rerun. No Aalto, Paderborn or deep training
was run. Original-source/output files were not used as execution destinations.

Original 03C/05D scripts rebuilt ten tables matching historical tables within
absolute tolerance 1e-11. Six original-named PNGs were produced; two representative
plots were visually inspected for legible axes/legends. Three independent review
PDFs were also generated. Final manuscript Figure3–6 identity/layout is not
asserted. The numbered registry has no invented PASS entries.

## Unvalidated or conditional

- Full raw-to-feature/tensor preparation: external window indexes and raw-path
  rebasing needed; inventory wrapper supplied, no one-click completeness claim.
- External/deep model fitting and complete 20-repeat training: not run.
- New dependency environment and actual Linux execution: not run; path-level
  adaptations tested and CI configuration supplied, hosted CI unexecuted.
- Figure6 FULL neighbor source, 06J/R20 differences, 04E normalization and Aalto
  sensor selection: unresolved, not repaired or promoted as verified.
- Table3–6/Figure3–5 numbering: final manuscript/captions not available; source
  evidence is indexed independently rather than assigning final numbers by guess.
- Five historical whitespace/style warnings are preserved to retain original
  bytes; `reports/whitespace_check.json` is not mislabeled PASS.

## Author decisions before publication

Approve the code license and copyright holders; actual authors/citation metadata;
repository name/URL, paper/software DOI if any; final captions/source bindings;
and redistribution of dataset-derived manifests and result tables. Decide how the
paper communicates the known scientific caveats. No personal author identity,
DOI, or license grant has been fabricated.

Local commits use a neutral preparation identity, not an invented paper author.
No remote repository was created, and no push/upload occurred. The source research
workspace remains read-only; the original 1,104 guarded files and C63 input hash
are checked separately from redacted public copies.
