"""Start real NeMo Gym services with prebuilt isolated environments, without GPU."""
import json, os, pathlib, signal, socket, subprocess, sys, time
import argparse
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--model-endpoint',required=True)
a=p.parse_args();settings=json.loads(pathlib.Path(a.config).read_text())
gym=pathlib.Path(settings['gym_root']);state=pathlib.Path(settings['state_root']);out=pathlib.Path(a.output);out.mkdir(exist_ok=True)
venvs=pathlib.Path(settings['components_root'])
actual=subprocess.check_output(['git','-C',str(gym),'rev-parse','HEAD'],text=True).strip()
if actual!=settings['gym_commit']:raise RuntimeError('NeMo Gym source pin changed')
with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
configs='resources_servers/example_single_tool_call/configs/example_single_tool_call.yaml,responses_api_models/vllm_model/configs/vllm_model_for_training.yaml'
cmd=[settings['gym_cli'],'env','start',f'+config_paths=[{configs}]',
     '++policy_base_url='+a.model_endpoint+'/v1','++policy_api_key=local-service-placeholder',
     '++policy_model_name='+os.environ.get('TRL_NEMO_POLICY_MODEL','qwen3-local-judge'),f'++uv_venv_dir={venvs}',
     '++skip_venv_if_present=true','++model_endpoint_readiness_timeout_seconds=0',
     '++server_spinup_timeout_seconds=120','++head_server.host=127.0.0.1',f'++head_server.port={port}',
     '++policy_model.responses_api_models.vllm_model.uses_reasoning_parser=false',
     '++policy_model.responses_api_models.vllm_model.uses_interleaved_reasoning=false',
     '++example_single_tool_call_simple_agent.responses_api_agents.simple_agent.max_steps=1',
     f'++results_dir={out}/results',f'++cache_dir={state}/nemo-service-cache']
env={**os.environ,'PATH':str(pathlib.Path.home()/'.local/bin')+':'+os.environ['PATH'],'NEMO_GYM_EXTRA_ROOTS':str(gym),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
log=(out/'services.log').open('w');proc=subprocess.Popen(cmd,cwd=gym,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result={'status':'running','scope':'real Gym weather-tool agent; CPU service record only','source_commit':actual}
try:
    import requests,yaml
    deadline=time.monotonic()+160
    while time.monotonic()<deadline:
        if proc.poll() is not None:raise RuntimeError(f'Gym exited {proc.returncode}')
        try:
            response=requests.get(f'http://127.0.0.1:{port}/global_config_dict_yaml',timeout=2)
            if response.status_code==200:
                config=yaml.safe_load(response.json() if response.headers.get('content-type','').startswith('application/json') else response.text)
                servers={k:v for k,v in config.items() if isinstance(v,dict) and 'responses_api_agents' in v}
                if servers:
                    result.update(agent_names=list(servers),head_port=port);break
        except (requests.RequestException,TypeError,ValueError):pass
        time.sleep(2)
    else:raise TimeoutError('Gym startup')
    agent=next(iter(servers.values()))['responses_api_agents']['simple_agent']
    agent_url=f"http://127.0.0.1:{agent['port']}"
    for _ in range(60):
        try:
            if requests.get(agent_url+'/health',timeout=2).status_code==200:break
        except requests.RequestException:pass
        time.sleep(1)
    print(json.dumps(dict(ready=True,agent_url=agent_url,head_url=f'http://127.0.0.1:{port}',source_commit=actual)),flush=True)
    rollouts=[]
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('op')=='close':break
        row=request['request']
        response=requests.post(agent_url+'/run',json=row,timeout=120);response.raise_for_status()
        rollout=response.json()
        if rollout.get('error') or rollout.get('mask_sample') or rollout.get('failure_kind') or rollout.get('failure_reason'):
            raise RuntimeError('invalid real Gym rollout')
        if not rollout.get('response',{}).get('output') or not isinstance(rollout.get('reward'),(int,float)):
            raise RuntimeError('missing real Gym output/reward')
        rollouts.append(dict(input=row,output=rollout))
        print(json.dumps(rollout),flush=True)
    result.update(status='complete',rollouts=rollouts)

except BaseException as e:result.update(status='failed',error=repr(e));raise
finally:
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    log.close();(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
