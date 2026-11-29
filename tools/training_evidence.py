"""Build auditable API-trajectory evidence without claiming example-script execution."""
import argparse
import hashlib
import json
from pathlib import Path
from compare_training import compare, is_vision_loss_pixel_input, require_vision_trajectory
from upstream_inventory import ROOT, check
from _runtime import framework_source_for_device

TASKS={
 'sft':'examples/scripts/sft_gemma3.py', 'dpo':'examples/scripts/dpo_vlm.py',
 'reward':'examples/scripts/reward_modeling.py','kto':'examples/scripts/kto.py',
 'bco':'examples/scripts/bco.py','cpo':'examples/scripts/cpo.py','orpo':'examples/scripts/orpo.py',
 'prm':'examples/scripts/prm.py','gkd':'examples/scripts/gkd.py','grpo':'examples/scripts/grpo_agent.py',
 'gspo':'examples/scripts/gspo.py',
 'online_dpo':'examples/scripts/online_dpo.py','nash_md':'examples/scripts/nash_md.py',
 'xpo':'examples/scripts/xpo.py','rloo':'examples/scripts/rloo.py',
 'sft_vlm':'examples/scripts/sft_vlm.py','dpo_vlm':'examples/scripts/dpo_vlm.py',
 'mpo':'examples/scripts/mpo_vlm.py','ppo':'examples/scripts/ppo/ppo.py',
 'openenv':'examples/scripts/openenv/catch.py','nemo':'examples/scripts/nemo_gym/train_multi_environment.py',
}

def harness(algorithm, device='cuda'):
    name=('training_environment.py' if algorithm=='openenv' else 'training_nemo.py' if algorithm=='nemo'
          else 'training_vlm.py' if algorithm in ('sft_vlm','dpo_vlm','mpo') else 'training_ppo.py' if algorithm=='ppo'
          else 'training_online_edges.py' if algorithm == 'nash_md' or (algorithm == 'rloo' and device == 'cuda') else 'training_parity.py')
    return ROOT/'tools'/name


def validate(record, config, lock):
    if record.get('kind')!='trainer-api-trajectory':raise ValueError('unrecognized trajectory protocol')
    candidate,reference=record['candidate'],record['reference']
    algorithm=candidate['algorithm']
    from training_parity import TRAINER_CLASSES
    expected=({'sft_vlm':'SFTTrainer','dpo_vlm':'DPOTrainer','mpo':'DPOTrainer','ppo':'PPOTrainer','openenv':'GRPOTrainer','nemo':'GRPOTrainer'}.get(algorithm) or TRAINER_CLASSES.get(algorithm))
    for report in (candidate,reference):
        actual=report.get('trainer_class','')
        if not actual.startswith('trl.') or actual.rsplit('.',1)[-1]!=expected:raise ValueError('algorithm/actual trainer class mismatch')
    if record['task']!=TASKS.get(algorithm):raise ValueError('algorithm/task mapping mismatch')
    if any(r['status']!='complete' or r['steps']<3 for r in (candidate,reference)):
        raise ValueError('at least three complete steps required')
    if record['comparison']['status']!='passed' or record['comparison']['failed_elements']!=0:
        raise ValueError('numerical comparison failed')
    if record['comparison']['atol']!=1e-5 or record['comparison']['rtol']!=1e-4:
        raise ValueError('comparison tolerance differs from declared FP32 protocol')
    comparison=record['comparison']
    items=comparison.get('items',[])
    if not items or comparison['tensor_count']!=len(items) or comparison['elements']!=sum(i['elements'] for i in items):
        raise ValueError('comparison tensor inventory missing or inconsistent')
    if comparison['elements']<=0 or any(i['failed']!=0 for i in items):
        raise ValueError('comparison contains failing or empty evidence')
    keys = {i['key'] for i in items}
    if len(keys) != len(items):
        raise ValueError('duplicate tensor evidence')
    require_vision_trajectory(candidate, {item['key'] for item in items if item['elements'] > 0})
    for item in items:
        if is_vision_loss_pixel_input(algorithm, item['key']) and item['max_abs'] != 0:
            raise ValueError('trainer loss inputs differ: ' + item['key'])
    for key in ('algorithm','steps','scope','training_arguments','forward_calls','data_order','grouped_batch_order'):
        left,right=reference.get(key),candidate.get(key)
        if key=='training_arguments':
            left={k:v for k,v in left.items() if k!='output_dir'}
            right={k:v for k,v in right.items() if k!='output_dir'}
        if left!=right:raise ValueError('candidate/reference configuration mismatch: '+key)
    if comparison['algorithm']!=algorithm or comparison['steps']!=candidate['steps']:
        raise ValueError('comparison does not describe this trajectory')
    if candidate['identity']['backend']!='jittor' or reference['identity']['backend']!='torch':
        raise ValueError('incorrect backend identities')
    ci,ri=candidate['identity'],reference['identity']
    if ci['device'] not in ('cuda','ascend') or ci['device']!=ri['device'] or ci['hardware']!=ri['hardware']:
        raise ValueError('same hardware and accelerator reference required')
    if ci['framework_source_commit']!=framework_source_for_device(config, ci['device'])['commit']:
        raise ValueError('framework source differs')
    expected={p:h for p,h in lock['files'].items() if p.startswith('trl/')}
    for identity in (ci,ri):
        if identity['upstream_commit']!=lock['commit'] or identity['upstream_files_sha256']!=expected:
            raise ValueError('upstream source inventory differs')
        for name,version in {config['upstream']['package']:config['upstream']['default_version'],**config['companions']}.items():
            if identity['versions'].get(name)!=version:raise ValueError('dependency mismatch')
    runtime={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')}
    if ci['runtime_files_sha256']!=runtime:raise ValueError('integration source differs')
    for key in ('harness_sha256','initial_sha256','parameter_names','buffer_names'):
        if candidate[key]!=reference[key]:raise ValueError('trajectory source or inventory mismatch')
    harness_path = harness(algorithm, ci['device'])
    accepted_hashes = {hashlib.sha256(harness_path.read_bytes()).hexdigest()}
    if ci['device'] == 'cuda':
        historical_hash = config.get('historical_cuda_harnesses', {}).get(harness_path.name)
        if historical_hash is not None:
            accepted_hashes.add(historical_hash)
    if candidate['harness_sha256'] not in accepted_hashes:
        raise ValueError('capture harness changed')
    if algorithm in ('openenv','nemo'):
        files=('environment_rollout.py','openenv_worker.py') if algorithm=='openenv' else ('nemo_rollout.py','nemo_worker.py')
        expected={n:hashlib.sha256((ROOT/'tools'/n).read_bytes()).hexdigest() for n in files}
        if ci['device'] == 'cuda':
            historical = config.get('historical_cuda_harnesses', {})
            expected = {name: historical.get(name, digest) for name,digest in expected.items()}
        for report in (reference,candidate):
            if report.get('environment_harness_sha256')!=expected or len(report.get('environment_trajectory_sha256',''))!=64:
                raise ValueError('environment adapter/trace evidence differs')
        if algorithm=='nemo' and (candidate.get('environment_source_commit')!='69a514999667cebee03d8fd8bd0aec996a54a504'
                or candidate.get('environment_upstream_source_sha256')!=lock['files'][TASKS['nemo']]):
            raise ValueError('NeMo Gym or upstream parser source differs')
    if ci.get('fallback_before') is None or ci['fallback_after']!=ci['fallback_before'] or candidate['physical_checks']<=0:
        raise ValueError('missing physical zero-fallback evidence')
    if not record.get('limitations'):raise ValueError('bounded API scope must list limitations')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    compared=compare(a.reference,a.candidate)
    candidate=json.loads((a.candidate/'result.json').read_text())
    reference=json.loads((a.reference/'result.json').read_text())
    vision=candidate['algorithm'] in ('sft_vlm','dpo_vlm','mpo')
    record=dict(kind='trainer-api-trajectory',task=TASKS[candidate['algorithm']],
        candidate=candidate,reference=reference,comparison=compared,
        limitations=('API-level tiny random Qwen2-VL image-only FP32 fixture' if vision else 'API-level tiny random Qwen3 FP32 fixture')+
        ' only; official example scripts were not executed; no pretrained task quality, '+('video, ' if vision else 'multimodal, ')+
        'LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.')
    if candidate['algorithm']=='openenv':
        record['limitations']='Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random CUDA policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance.'
    elif candidate['algorithm']=='nemo' and candidate['identity']['device']=='ascend':
        record['limitations'] = ('Three FP32 steps through real NeMo Gym weather tool and verifier on Ascend, '
                                 'using a frozen official Qwen3-0.6B Transformers rollout service. '
                                 'The trainer uses compact encodings of external tokens and no external '
                                 'importance correction. Scope excludes policy quality, on-policy weight '
                                 'synchronization, vLLM, other tools, LoRA, and checkpoint resume.')
    elif candidate['algorithm']=='nemo':
        record['limitations']='Bounded real NeMo Gym weather-tool integration through the official HTTP/parser helper and GRPO rollout_func. A frozen native vLLM Qwen3-0.6B policy supplies external rollouts to a tiny random CUDA training model; this is NOT on-policy weight synchronization. No original example-script execution, policy quality, stochastic sampling, other tools, LoRA, checkpoint-resume, precision or hardware acceptance.'
    if candidate['identity']['device'] == 'ascend':
        record['limitations'] = candidate['scope'] + '. ' + record['limitations'].replace('CUDA policy','Ascend policy')
    config=json.loads((ROOT/'compatibility.json').read_text());lock,_=check()
    validate(record,config,lock)
    a.output.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
