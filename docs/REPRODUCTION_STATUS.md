# Reproduction status and paper-source registry

## Engineering verification: 22 October 2026

The current [engineering report](../reports/engineering_validation_20261022.json)
records 22 passing unit tests, editable installation and dependency checks,
937 passing public-source/evidence hash checks, nine passing offline numerical
checks, and ten matching tables from original 03C/05D scripts. Three PDF review
plots and six PNG plots were generated in fresh `runs/` directories. A separate
before/after check confirmed that all 984 files in the baseline source, data,
output, result, configuration and provenance trees remained unchanged.

This stage performed **no model training** and accessed no external dataset or
original research workspace. Local checks used the existing Python 3.13.14
Windows environment. The expanded Python 3.11/3.13 Linux/Windows CI matrix is
configured but has not been run on GitHub. The earlier fresh-install and MCC5
smoke records remain historical evidence, not new executions.

The [paper–code map](PAPER_CODE_MAP.md) identifies components and saved evidence.
Licensing and final citation metadata remain pending; no license grant, author
identity, DOI or final numbered manuscript mapping has been invented.

## Interpretation of the preserved records

Four levels must not be conflated:

1. **SAVED**: historical output preserved, with source SHA256.
2. **OFFLINE_PASS**: arithmetic independently rebuilt from saved file predictions
   or run metrics and compared numerically.
3. **REAL_SMOKE_PASS**: limited real-data execution succeeded; not a full rerun.
4. **FULL_TRAINING_NOT_RUN**: all 20-repeat training results have not been rerun.

The durable numerical report is `results/rebuilt/verification.json`. It records
nine passing checks: MCC5 720 run metrics and 36 mean/SD groups, external 18
mean/SD groups per dataset, R20 120 metrics and six summary groups, nine sets of
960 paired file-run observations, density-risk arithmetic on 8,640 pairs, and BSM
from 60 original R20 selected-reference sets.

External Aalto/Paderborn checks begin with saved run metrics; their predictions
were not independently reevaluated. This does not resolve Aalto sensor selection.

The real-data smoke is restricted to MCC5 C63 after its exact historical input
hash was checked, one fraction, one repeat, LightGBM, CBI-LUCF and Label-uniform.
Its validation record is separate from historical results. It is not substituted
for any FULL result. No Aalto, Paderborn or deep training was performed here.

## Numbered Table 3–6 / Figure 3–6

The candidate does not contain an authoritative final manuscript or a registry
that binds all eight final numbers to artifact names. Existing source registries
use identifiers such as `Table_PL_1`, not final manuscript numbers. Therefore
**no numbered item is labeled PASS merely because related statistics passed**.
The per-item state is `reports/paper_items.csv`; the independently verified
numeric artifact registry is `reports/numerical_artifacts.csv`.

| Paper item | Status | Available source / specific limitation |
|---|---|---|
| Table 3 | NUMBERING_UNCONFIRMED | Protocol/CBI saved registries and rebuilt MCC5 summaries; final caption needed |
| Table 4 | NUMBERING_UNCONFIRMED | Paired-error source and nine rebuilt 960-observation groups; final caption needed |
| Table 5 | NUMBERING_UNCONFIRMED | External and deep saved/rebuilt tables available; final caption needed |
| Table 6 | NUMBERING_UNCONFIRMED | External and deep saved/rebuilt tables available; final caption needed |
| Figure 3 | NUMBERING_AND_LAYOUT_UNCONFIRMED | BSM/CBI source registries; review plots are not final-layout replicas |
| Figure 4 | NUMBERING_AND_LAYOUT_UNCONFIRMED | Classical comparison/paired source tables and review plots available |
| Figure 5 | NUMBERING_AND_LAYOUT_UNCONFIRMED | Failure-anatomy/deep evidence available; final caption/layout needed |
| Figure 6 | BLOCKED_KNOWN_FULL_NEIGHBOR_ISSUE | 06J/R20 differences and missing FULL 09 embedding summary remain open; no SMOKE substitution |

The reported 59.0% joint criterion has not been revalidated in this candidate.
No new threshold is chosen and no test/feature normalization is repaired here.
The known 04E and 06J caveats remain explicit in `internal/OPEN_ISSUES.md`.

The PDF outputs in `results/rebuilt` are newly rendered **review figures**:
classical macro-F1, paired error states, and R20 macro-F1. Their source numbers are
checked; exact reproduction of final Figure 3–6 layouts is not claimed.
