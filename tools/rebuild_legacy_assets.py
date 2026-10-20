"""Run original statistics/plot scripts against saved small tables, in isolation."""
import argparse, json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from gearbox_support.paths import ROOT, new_run
from gearbox_support.runtime import stage_code


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--module', choices=['cbi','external'],required=True)
    ap.add_argument('--tag',required=True);args=ap.parse_args()
    workspace=new_run(args.tag);adaptations=stage_code(workspace)
    if args.module=='cbi':
        source=ROOT/'outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results/V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel'
        historical=ROOT/'outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results/V7_03C_mcc5_coverage_aware_cbi_evidence_pack'
        script='src/kcte_rra_v7/mcc5/03_coverage_aware_cbi/v7_03C_mcc5_coverage_aware_cbi_evidence_pack.py'
        inputs=['--source_03b_dir',str(source)]
    else:
        base=ROOT/'outputs/kcte_rra_v7/external_support/main'
        historical=base/'results/V7_05D_external_paper_ready_summary_pack'
        script='src/kcte_rra_v7/external/v7_05D_external_paper_ready_summary_pack.py'
        inputs=['--source_05b_dir',str(base/'results/V7_05B_external_framework_evaluation_pack'),
                '--source_05c_dir',str(base/'audit/V7_05C_paderborn_saturation_boundary_audit')]
    out=workspace/'artifacts'
    cmd=[sys.executable,'-B',str(workspace/script),'--root',str(workspace),'--out_dir',str(out),*inputs]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(workspace/'.matplotlib'))
    with (workspace/'execution.log').open('w',encoding='utf-8') as log:
        result=subprocess.run(cmd,cwd=workspace,env=env,stdout=log,stderr=subprocess.STDOUT)
    checks=[]
    if result.returncode==0:
        for file in sorted(out.glob('*.csv')):
            if 'hash' in file.name or not (historical/file.name).exists():continue
            try:
                a,b=pd.read_csv(file),pd.read_csv(historical/file.name)
                pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=0,atol=1e-11)
                checks.append({'table':file.name,'status':'PASS','rows':len(a)})
            except (AssertionError,ValueError) as exc:
                checks.append({'table':file.name,'status':'FAIL','reason':str(exc)[:400]})
    report={'module':args.module,'return_code':result.returncode,'status':'PASS' if result.returncode==0 and checks and all(c['status']=='PASS' for c in checks) else 'FAIL',
            'tables':checks,'rendered_png':[p.name for p in out.glob('*.png')],
            'training_executed':False,'final_paper_numbering_confirmed':False}
    (workspace/'path_adaptations.json').write_text(json.dumps(adaptations,indent=2),encoding='utf-8')
    (workspace/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
