"""Optional one-time extraction of two compact file-level evidence tables.

All source files are opened read-only and checked against historical hash records
before CSV parsing. No raw signal or window prediction bank is opened.
"""
import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gearbox_support.paths import ROOT, sha256


def extract(source_root, relative, expected_hash, columns, destination):
    source = source_root / relative
    if source_root.resolve() not in source.resolve().parents:
        raise ValueError('Source path escaped source root')
    actual = sha256(source)
    if actual != expected_hash:
        raise ValueError(f'Historical hash mismatch: {relative}')
    target = ROOT / destination
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with source.open(encoding='utf-8-sig', newline='') as inp, target.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf-8', newline='') as out:
                reader = csv.DictReader(inp)
                missing = set(columns) - set(reader.fieldnames)
                if missing:
                    raise ValueError(missing)
                writer = csv.DictWriter(out, fieldnames=columns, lineterminator='\n')
                writer.writeheader()
                for row in reader:
                    writer.writerow({c: row[c] for c in columns})
                    n += 1
    return {'source_relative': relative, 'source_sha256': actual,
            'candidate_relative': destination, 'candidate_sha256': sha256(target),
            'rows': n, 'columns': columns, 'transformation': 'CSV column projection + deterministic gzip; no numeric recomputation'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-root', type=Path, required=True)
    args = ap.parse_args()
    source = args.source_root.resolve(strict=True)
    if source == ROOT or ROOT in source.parents:
        raise ValueError('Use the separate original source root')
    a = 'outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results/V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel/filelevel_eval/08_filelevel_eval_file_predictions.csv'
    b = 'outputs/kcte_rra_v7/MCC5/04_failure_anatomy_cdm/main/results/V7_04D2_mcc5_thin_support_refinement_audit/01_thin_support_refinement_bank.csv'
    records = [extract(source, a, '343324b30d3d62aaef44a62f4a0c5fe6404e7fdb8fcabadb414353cbf46a7d3c',
        ['file_key', 'effective_split', 'seed', 'repeat_id', 'selector', 'classifier', 'budget', 'fraction', 'y_true_eval', 'y_pred_eval'],
        'results/evidence/mcc5_03B_file_predictions.csv.gz'),
        extract(source, b, '78c4361e74e8223eabb2de64db5b8434f402ae11f7723d69a38c6262a7158521',
        ['classifier', 'fraction', 'budget', 'repeat_id', 'seed', 'file_name', 'y_true', 'left_y_pred', 'right_y_pred',
         'transition_state', 'left_support', 'right_support', 'left_density_risk', 'right_density_risk',
         'thin_unresolved_no_improvement'], 'results/evidence/mcc5_paired_support.csv.gz')]
    (ROOT / 'provenance/derived_evidence.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
