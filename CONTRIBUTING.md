# Contributing

Use a source checkout and follow the installation and dataset-free checks in
the [README](README.md). Keep raw data, features, tensors, trained weights and
local paths out of Git. New generated outputs belong under a fresh `runs/<tag>/`.

This repository preserves the V7 manuscript baseline. Engineering and
documentation changes should retain the algorithm implementations, fixed splits,
historical manifests, original input hashes and saved metrics. Aalto retains
acc3, acc4, acc1. Scientific changes need a separately identified experiment
and must not overwrite baseline evidence.

For execution changes, include relevant lightweight tests and describe external
inputs still required. Run `tools/check_candidate.py` and `tools/release_audit.py`
to check source/evidence integrity and public payload. GitHub Actions performs
dataset-free checks; it never launches full training.

Report problems with the command, Python/platform version and a minimal error
log after removing private paths and credentials. State whether the issue occurs
without external data. Dataset access remains subject to providers' terms.

Citation and licensing status are documented in [CITATION.md](CITATION.md) and
[LICENSE_PENDING.md](LICENSE_PENDING.md). No open-source license is currently
granted; contributions do not establish redistribution rights for third-party data.
