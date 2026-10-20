"""Read copied historical summary CSVs; do not regenerate or evaluate models."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    catalog = json.loads((ROOT / 'configs/baseline_results.json').read_text(encoding='utf-8'))
    for table in catalog['tables']:
        with (ROOT / table['path']).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        columns = ['dataset', 'selector', 'classifier', 'fraction', 'budget', 'n_repeats',
                   'file_macro_f1_mean', 'file_macro_f1_std']
        print(json.dumps({'table': table['id'], 'source': table['path'],
                          'historical_rows': [{k: r[k] for k in columns if k in r} for r in rows]},
                         ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
