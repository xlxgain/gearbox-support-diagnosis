"""Audit Git-eligible payload, provenance, private paths and large files."""
import argparse, ast, csv, json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gearbox_support.paths import ROOT, sha256


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--write-report',action='store_true');args=ap.parse_args()
    git=subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT,capture_output=True,check=True).stdout
    paths=sorted(set(x.decode('utf-8') for x in git.split(b'\0') if x))
    findings,sizes,syntax=[],[],[]
    patterns={
      'private_machine_path':re.compile(r'(?i)(?:[a-z]:[\\/](?:lxl|users)[\\/]|/(?:Users|home)/[^/\s]+/)'),
      'private_key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
      'service_token':re.compile(r'(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{35,})')}
    forbidden={'.npy','.npz','.pt','.pth','.pkl','.pickle','.joblib','.mat','.zip','.7z','.pyc'}
    for relative in paths:
        p=ROOT/relative
        if not p.is_file():continue
        size=p.stat().st_size;sizes.append({'path':relative,'bytes':size})
        if size>5*1024*1024 or p.suffix.lower() in forbidden:findings.append({'path':relative,'issue':'oversize_or_forbidden_payload','bytes':size})
        if p.suffix.lower() in {'.py','.csv','.json','.txt','.md','.toml','.yml','.yaml','.log','.cff'}:
            text=p.read_text(encoding='utf-8-sig')
            for name,pattern in patterns.items():
                if pattern.search(text):findings.append({'path':relative,'issue':name})
            if p.suffix=='.py':
                try:ast.parse(text)
                except SyntaxError as exc:syntax.append({'path':relative,'error':str(exc)})
    with (ROOT/'provenance/source_mapping_sha256.csv').open(encoding='utf-8') as f:mapped=list(csv.DictReader(f))
    mismatch=[x['candidate_relative'] for x in mapped if not (ROOT/x['candidate_relative']).is_file() or sha256(ROOT/x['candidate_relative'])!=x['candidate_sha256']]
    result={'status':'PASS' if not findings and not syntax and not mismatch else 'FAIL','git_eligible_files':len(sizes),'git_eligible_bytes':sum(x['bytes'] for x in sizes),'largest_files':sorted(sizes,key=lambda x:x['bytes'],reverse=True)[:10],'findings':findings,'syntax_errors':syntax,'source_mapping_mismatches':mismatch,'git_remotes':subprocess.run(['git','remote'],cwd=ROOT,capture_output=True,text=True).stdout.splitlines(),'not_asserted':['Dataset redistribution approval','License grant','Final manuscript numbering','Complete training reproducibility','Unexecuted hosted CI status']}
    if args.write_report:(ROOT/'reports/release_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2));return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
