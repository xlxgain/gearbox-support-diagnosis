"""Redact machine roots in candidate text, preserving original hashes/lineage.

One-time publication preparation. Source project is never accessed. A private
phase-one snapshot must exist before applying changes. Numeric fields untouched.
"""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gearbox_support.paths import ROOT, sha256


def main():
    local = ROOT / 'internal/export_local_context.json'
    if not local.exists():
        raise SystemExit('One-time local context missing; no automatic root guessing')
    context = json.loads(local.read_text())
    mapping = {context['source_root']: '${ORIGINAL_ROOT}', context['candidate_root']: '${CANDIDATE_ROOT}'}
    substitutions = []
    for original, replacement in mapping.items():
        for form in {original, original.replace('\\','/'), original.replace('\\','\\\\')}:
            substitutions.append((form, replacement))
    if not (ROOT / '.local/phase1_snapshot.zip').exists():
        raise SystemExit('Private phase-one snapshot is required')
    changed = []
    allowed = {'.py', '.csv', '.json', '.md', '.txt', '.log', '.toml', '.yml', '.yaml'}
    for path in ROOT.rglob('*'):
        if not path.is_file() or path.suffix not in allowed:
            continue
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {'.git', '.local', 'runs'} or rel.as_posix() in {'configs/paths.local.json', 'internal/export_local_context.json'}:
            continue
        original = path.read_bytes()
        content = original.decode('utf-8-sig')
        for old, new in substitutions:
            content = content.replace(old, new)
        # Ignore BOM-only differences. Only write when a root substitution occurred.
        if content != original.decode('utf-8-sig'):
            bom = b'\xef\xbb\xbf' if original.startswith(b'\xef\xbb\xbf') else b''
            path.write_bytes(bom + content.encode('utf-8'))
            changed.append({'path': rel.as_posix(), 'transformation': 'machine_root_redaction_only', 'sha256': sha256(path)})
    path = ROOT / 'provenance/source_mapping_sha256.csv'
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f); fields = list(reader.fieldnames); rows = list(reader)
    for new in ['transformation', 'disposition']:
        if new not in fields:fields.append(new)
    for row in rows:
        dest = ROOT / row['candidate_relative']
        row['candidate_sha256'] = sha256(dest)
        row['byte_identical'] = str(row['candidate_sha256'] == row['source_sha256'])
        row['transformation'] = 'none' if row['byte_identical']=='True' else 'machine_root_redaction_only'
        row['disposition'] = 'retained'
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader();writer.writerows(rows)
    (ROOT / 'provenance/public_redactions.json').write_text(json.dumps(changed, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'redacted_candidate_files': len(changed), 'original_source_accessed': False}))


if __name__ == '__main__':
    main()
