"""Portable paths and read-only input verification. No experiment semantics."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def portable(value: str) -> str:
    value = value.replace('\\', '/')
    return value.replace('src/kcte_rra_v7/MCC5/', 'src/kcte_rra_v7/mcc5/')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def configuration(path=None):
    file = Path(path) if path else ROOT / 'configs/paths.example.json'
    data = json.loads(file.read_text(encoding='utf-8'))
    if data.get('candidate_root', '.') != '.' or data.get('runtime_output_root', 'runs') != 'runs':
        raise ValueError('Candidate root/output are fixed to this checkout and its runs directory')
    data['_config_parent'] = str(file.resolve().parent)
    return data


def external(value, config):
    if not value:
        raise ValueError('Input is not configured; set an external path in paths.local.json.')
    path = Path(portable(str(value))).expanduser()
    if not path.is_absolute():
        path = Path(config['_config_parent']) / path
    return path.resolve(strict=True)


def verified_feature(dataset, config):
    path = external(config['external_feature_csv'][dataset], config)
    if not path.is_file():
        raise ValueError(f'{dataset} feature input must be a file')
    expected = json.loads((ROOT / 'configs/external_inputs.json').read_text())
    record = next(r for r in expected['inputs'] if r['id'] == dataset + '_C63')
    observed = sha256(path)
    if observed != record['historical_sha256']:
        raise ValueError(f'{dataset} feature SHA256 differs from the historical baseline: {observed}')
    return path, {'dataset': dataset, 'sha256': observed, 'size_bytes': path.stat().st_size}


def new_run(tag: str) -> Path:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', tag) or tag in {'.', '..'}:
        raise ValueError('Run tag must be a short simple name, without slashes.')
    runs = ROOT / 'runs'
    if runs.is_symlink() or ROOT not in runs.resolve().parents:
        raise ValueError('Run root must be a real directory inside the candidate')
    runs.mkdir(exist_ok=True)
    target = runs / tag
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Refusing to reuse output directory: {target}')
    target.mkdir()
    if ROOT not in target.resolve().parents:
        raise ValueError('Output escaped candidate root.')
    return target
