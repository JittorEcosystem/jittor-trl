"""Source-bound CPU workflow evidence, separate from GPU trainer acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
from upstream_inventory import ROOT, check


def validate(record, config, lock):
    if record.get('kind')=='judge-api-pair':
        return validate_judge(record,config,lock)
    if record.get('kind') != 'dataset-transform-pair':
        raise ValueError('unknown workflow protocol')
    if record.get('task') != 'examples/datasets/ultrafeedback.py':
        raise ValueError('workflow/source mapping differs')
    left, right = record['reference'], record['candidate']
    expected_hash = hashlib.sha256((ROOT/'tools/validate_dataset.py').read_bytes()).hexdigest()
    expected_upstream = {p:h for p,h in lock['files'].items() if p.startswith('trl/')}
    for report, backend in ((left,'torch'),(right,'jittor')):
        identity=report['identity']
        if report.get('status')!='passed' or report.get('kind')!='data-preparation':
            raise ValueError('incomplete data preparation')
        if report.get('source')!=record['task'] or report.get('source_sha256')!=lock['files'][record['task']]:
            raise ValueError('transformation source differs')
        if report.get('harness_sha256')!=expected_hash:
            raise ValueError('data harness differs')
        if report.get('device')!='cpu' or identity.get('device')!='cpu' or identity.get('backend')!=backend:
            raise ValueError('data preparation is CPU only')
        if identity.get('upstream_commit')!=lock['commit'] or identity.get('upstream_files_sha256')!=expected_upstream:
            raise ValueError('installed upstream differs')
        for name, version in {config['upstream']['package']:config['upstream']['default_version'],**config['companions']}.items():
            if identity['versions'].get(name)!=version:
                raise ValueError('dependency mismatch')
        if hashlib.sha256(json.dumps(report['payload'],sort_keys=True).encode()).hexdigest()!=report.get('payload_sha256'):
            raise ValueError('data artifact digest differs')
        if (report['rows'], report['negative_labels'], report['positive_labels'])!=(20,8,12):
            raise ValueError('rating boundary fixture differs')
        payload=report['payload']
        if set(payload)!= {'train','test'} or len(payload['train'])!=19 or len(payload['test'])!=1:
            raise ValueError('incomplete split')
        rows=payload['train']+payload['test']
        wanted=[dict(prompt=[dict(role='user',content='Question '+str(i))],
                     completion=[dict(role='assistant',content='Answer '+str(i))],label=i%10+1>=5) for i in range(20)]
        if sorted(rows,key=lambda x:x['prompt'][0]['content'])!=sorted(wanted,key=lambda x:x['prompt'][0]['content']):
            raise ValueError('transformation output differs')
    if left['payload']!=right['payload']:
        raise ValueError('native/candidate data differs')
    ci=right['identity']
    if ci['framework_source_commit']!=config['framework_source']['commit']:
        raise ValueError('framework differs')
    runtime={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')}
    if ci['runtime_files_sha256']!=runtime or ci.get('fallback_before') is None or ci['fallback_before']!=ci.get('fallback_after'):
        raise ValueError('integration identity/fallback differs')
    if not record.get('limitations'):
        raise ValueError('workflow scope must be bounded')


def validate_judge(record,config,lock):
    source='examples/scripts/evals/judge_tldr.py'
    if record.get('task')!=source:raise ValueError('judge task differs')
    expected_hash=hashlib.sha256((ROOT/'tools/validate_judge.py').read_bytes()).hexdigest()
    expected_upstream={p:h for p,h in lock['files'].items() if p.startswith('trl/')}
    for report,backend in ((record['reference'],'torch'),(record['candidate'],'jittor')):
        i=report['identity']
        if report.get('kind')!='judge-api' or report.get('status')!='passed':raise ValueError('incomplete judge API run')
        if report.get('device')!='cpu' or i.get('device')!='cpu' or i.get('backend')!=backend:
            raise ValueError('judge client acceptance is CPU only')
        if report.get('source')!=source or report.get('source_sha256')!=lock['files'][source] or report.get('harness_sha256')!=expected_hash:
            raise ValueError('judge source/harness differs')
        if i.get('upstream_commit')!=lock['commit'] or i.get('upstream_files_sha256')!=expected_upstream:
            raise ValueError('installed upstream differs')
        for name,version in {config['upstream']['package']:config['upstream']['default_version'],**config['companions']}.items():
            if i['versions'].get(name)!=version:raise ValueError('dependency mismatch')
        actual=report.get('judge_class','')
        if not actual.startswith('trl.') or actual.rsplit('.',1)[-1]!='OpenAIPairwiseJudge':raise ValueError('judge class differs')
        if len(report['prompts'])!=2 or len(report['pairs'])!=2 or any(len(p)!=2 or not all(isinstance(s,str) and s.strip() for s in p) for p in report['pairs']):
            raise ValueError('missing judge inputs')
        winners=report['winners']
        if len(winners)!=2 or any(type(w) is not int or w not in (0,1) for w in winners):raise ValueError('invalid winners')
        if report['model_win_rate']!=sum(w==1 for w in winners)/2:raise ValueError('incorrect aggregate')
    for key in ('prompts','pairs','winners','model_win_rate','service','judge_class','client_versions'):
        if record['reference'][key]!=record['candidate'][key]:raise ValueError('native/candidate judge results differ')
    if record['candidate']['client_versions'].get('openai')!='1.109.1':raise ValueError('judge SDK pin differs')
    ci=record['candidate']['identity']
    runtime={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')}
    if ci['framework_source_commit']!=config['framework_source']['commit'] or ci['runtime_files_sha256']!=runtime:
        raise ValueError('integration source differs')
    if ci.get('fallback_before') is None or ci.get('fallback_after')!=ci['fallback_before']:
        raise ValueError('fallback interval differs')
    if not record.get('limitations'):raise ValueError('judge scope must be bounded')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',choices=('dataset','judge'),default='dataset')
    a=p.parse_args()
    record=dict(kind='dataset-transform-pair',task='examples/datasets/ultrafeedback.py',
                reference=json.loads(a.reference.read_text()),candidate=json.loads(a.candidate.read_text()),
                limitations='Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples.')
    if a.protocol=='judge':
        record.update(kind='judge-api-pair',task='examples/scripts/evals/judge_tldr.py',
            limitations='Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim.')
    lock,_=check();validate(record,json.loads((ROOT/'compatibility.json').read_text()),lock)
    a.output.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':main()
