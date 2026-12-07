"""Fail-closed comparison of independently captured full training trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


_VISION_ALGORITHMS = frozenset(("sft_vlm", "dpo_vlm", "mpo"))


def is_vision_loss_pixel_input(algorithm, key):
    return algorithm in _VISION_ALGORITHMS and key.startswith("loss_inputs/") and key.endswith("/pixel_values")


def require_vision_trajectory(report, tensor_names):
    """Require observations on both sides of the multimodal forward pass."""
    if report["algorithm"] not in _VISION_ALGORITHMS:
        return
    policy_calls = report["forward_calls"].get("policy", 0)
    if policy_calls < report["steps"]:
        raise ValueError("missing multimodal policy forward calls")
    for step in range(report["steps"]):
        key = f"loss_inputs/{step}/pixel_values"
        if key not in tensor_names:
            raise ValueError("missing multimodal tensor: " + key)
    for call in range(policy_calls):
        prefix = f"forward/policy/{call}"
        for key in (f"{prefix}/inputs/pixel_values", f"{prefix}/logits",
                    f"input_gradients/{call}/pixel_values"):
            if key not in tensor_names:
                raise ValueError("missing multimodal tensor: " + key)


def compare(reference, candidate, atol=1e-5, rtol=1e-4):
    reference, candidate = Path(reference), Path(candidate)
    reports = [json.loads((p/'result.json').read_text()) for p in (reference,candidate)]
    left,right = reports
    if left.get('algorithm') in ('openenv','nemo'):
        for key in ('environment_trajectory_sha256','environment_harness_sha256','environment_source_commit','environment_upstream_source_sha256'):
            if left.get(key)!=right.get(key):raise ValueError('environment evidence differs: '+key)
        for path,report in zip((reference,candidate),reports):
            trace=json.loads((path/'environment-trajectories.json').read_text())
            digest=hashlib.sha256(json.dumps(trace,sort_keys=True).encode()).hexdigest()
            if digest!=report.get('environment_trajectory_sha256') or len(trace)!=report['steps']:
                raise ValueError('environment trace missing or changed')
    for report in reports:
        if report['status']!='complete':raise ValueError('incomplete execution')
    for key in ('algorithm','steps','scope','initial_sha256','harness_sha256','training_arguments','forward_calls','parameter_names','buffer_names','trainer_class'):
        # Output paths are intentionally different between processes.
        l,r=left[key],right[key]
        if key=='training_arguments':
            l={k:v for k,v in l.items() if k!='output_dir'}
            r={k:v for k,v in r.items() if k!='output_dir'}
        if l!=r:raise ValueError('run configuration mismatch: '+key)
    if left['identity']['backend']!='torch' or right['identity']['backend']!='jittor':
        raise ValueError('reference/candidate identities differ')
    for key in ('hardware','device','upstream_commit','upstream_files_sha256'):
        if left['identity'][key]!=right['identity'][key]:raise ValueError('runtime mismatch: '+key)
    if right['identity'].get('fallback_before') is None or right['identity'].get('fallback_after')!=right['identity']['fallback_before']:
        raise ValueError('missing zero-fallback interval')
    if right.get('physical_checks',0)<=0:raise ValueError('missing physical placement checks')
    for key,value in left['identity']['versions'].items():
        if key!='torch' and right['identity']['versions'].get(key)!=value:raise ValueError('dependency mismatch: '+key)
    metadata=[json.loads((p/'metadata.json').read_text()) for p in (reference,candidate)]
    if metadata[0]!=metadata[1]:raise ValueError('None, scalar, or dtype semantics differ')
    for p,report in zip((reference,candidate),reports):
        if hashlib.sha256((p/'arrays.npz').read_bytes()).hexdigest()!=report['arrays_sha256']:
            raise ValueError('array artifact digest differs')
    items=[]
    with np.load(reference/'arrays.npz',allow_pickle=False) as a, np.load(candidate/'arrays.npz',allow_pickle=False) as b:
        if set(a.files)!=set(b.files):raise ValueError('tensor inventories differ')
        names=left['parameter_names']['policy']
        if not names or left['steps']<1:raise ValueError('empty workload')
        for role,role_names in left['parameter_names'].items():
            for name in role_names+left['buffer_names'][role]:
                if 'initial/'+role+'/'+name not in a.files:raise ValueError('missing initial tensor: '+name)
        for step in range(left['steps']):
            for name in names:
                gradient='step/'+str(step)+'/gradients/'+name
                if gradient not in a.files and not (gradient in metadata[0] and metadata[0][gradient] is None):
                    raise ValueError('missing parameter gradient: '+gradient)
                if 'step/'+str(step+1)+'/parameters/'+name not in a.files:
                    raise ValueError('missing updated parameter: '+name)
                if gradient in a.files and 'step/'+str(step+1)+'/optimizer/'+name+'/momentum_buffer' not in a.files:
                    raise ValueError('missing optimizer momentum: '+name)
            if 'loss/'+str(step) not in a.files:raise ValueError('missing loss step')
        for key in a.files:
            x,y=a[key],b[key]
            if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('shape/dtype differs: '+key)
            exact = (key.startswith('initial/') or '/inputs/' in key or x.dtype.kind not in 'fc'
                     or is_vision_loss_pixel_input(left['algorithm'], key))
            if x.dtype.kind in 'fc':
                if not np.array_equal(np.isnan(x),np.isnan(y)) or not np.array_equal(np.isposinf(x),np.isposinf(y)) or not np.array_equal(np.isneginf(x),np.isneginf(y)):
                    raise ValueError('nonfinite semantics differ: '+key)
                if not np.isfinite(x).all():
                    # Official PPO logs unbiased sample variance of one statistic
                    # when every statistics dimension has length one. That metric
                    # is mathematically undefined; training tensors must be finite.
                    args=left['training_arguments']
                    singleton_ppo_variance=(left['algorithm']=='ppo' and key.startswith('metrics/') and key.endswith('/val/ratio_var')
                        and x.shape==() and np.isnan(x).all() and np.isnan(y).all()
                        and all(args.get(n)==1 for n in ('num_ppo_epochs','num_mini_batches','gradient_accumulation_steps')))
                    if not singleton_ppo_variance:raise ValueError('nonfinite tensor: '+key)
                    items.append(dict(key=key,elements=1,failed=0,max_abs=0.,exact=True,
                        nonfinite_reason='Both backends report NaN for unbiased variance of one PPO statistic.'))
                    continue
            delta=np.abs(x.astype(np.float64)-y.astype(np.float64))
            good=(x==y) if exact else delta <= atol+rtol*np.abs(x)
            items.append(dict(key=key,elements=int(x.size),failed=int(np.count_nonzero(~good)),max_abs=float(delta.max(initial=0)),exact=exact))
        for role in ('reference','teacher'):
            for key in (k for k in a.files if k.startswith('final/'+role+'/')):
                initial=key.replace('final/','initial/',1)
                for z in (a,b):
                    if not np.array_equal(z[initial],z[key]):raise ValueError('frozen model changed: '+key)
    require_vision_trajectory(left, {item['key'] for item in items if item['elements'] > 0})
    failed=sum(i['failed'] for i in items)
    return dict(status='passed' if failed==0 else 'failed',atol=atol,rtol=rtol,
                algorithm=left['algorithm'],steps=left['steps'],tensor_count=len(items),
                elements=sum(i['elements'] for i in items),failed_elements=failed,
                max_abs=max((i['max_abs'] for i in items),default=0),items=items,
                reference_result_sha256=hashlib.sha256((reference/'result.json').read_bytes()).hexdigest(),
                candidate_result_sha256=hashlib.sha256((candidate/'result.json').read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    report=compare(a.reference,a.candidate)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='items'}))
    raise SystemExit(0 if report['status']=='passed' else 1)
