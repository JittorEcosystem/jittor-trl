"""Compare completed trajectories and optionally import only accepted evidence."""
import argparse,json,sys,traceback
from pathlib import Path
from compare_training import compare
import training_evidence
import support_matrix

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--import-passed',action='store_true');a=p.parse_args()
    summary=[]
    for candidate in sorted(a.directory.glob('*-jittor')):
        algorithm=candidate.name[:-7];reference=a.directory/(algorithm+'-torch')
        reports=[path/'result.json' for path in (reference,candidate)]
        if not all(path.exists() for path in reports):continue
        if any(json.loads(path.read_text()).get('status')!='complete' for path in reports):
            summary.append(dict(algorithm=algorithm,status='execution incomplete or failed'));continue
        try:
            compared=compare(reference,candidate)
            (a.directory/(algorithm+'-comparison.json')).write_text(json.dumps(compared,indent=2)+'\n')
            summary.append({k:v for k,v in compared.items() if k!='items'})
            if compared['status']=='passed' and a.import_passed:
                acceptance=a.directory/(algorithm+'-acceptance.json')
                sys.argv=['training_evidence',str(reference),str(candidate),'--output',str(acceptance)]
                training_evidence.main()
                sys.argv=['support_matrix','--training-record',str(acceptance)]
                support_matrix.main()
        except Exception as error:
            traceback.print_exc();summary.append(dict(algorithm=algorithm,status='rejected',error=repr(error)))
    (a.directory/'collection-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
