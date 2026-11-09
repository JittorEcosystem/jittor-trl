"""Real NeMo Gym rollouts through the pinned upstream example's HTTP/parser code.

The external rollout policy is frozen. This fixture checks the external
rollout interface and gradient trajectory, not on-policy weight synchronization.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace
from upstream_inventory import ROOT, check

class NemoGymRollout:
    def __init__(self, python, config, endpoint, output, *, project_tiny_vocab=False):
        self.output=output;self.records=[]
        self.project_tiny_vocab = project_tiny_vocab
        settings=json.loads(Path(config).read_text())
        self.source_commit=settings['gym_commit']
        rows=[json.loads(line) for line in (Path(settings['gym_root'])/'resources_servers/example_single_tool_call/data/example.jsonl').read_text().splitlines()]
        first=rows[0];self.items=[]
        for tool in (True,False):
            row=copy.deepcopy(first)
            row['responses_create_params'].update(max_output_tokens=64,temperature=0.,top_p=1.)
            row['responses_create_params']['tool_choice']={'type':'function','name':'get_weather'} if tool else 'none'
            self.items.append(row)
        env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','JITTOR_TORCH_SHIM')}
        env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if self.project_tiny_vocab:
            env['TRL_NEMO_POLICY_MODEL'] = 'Qwen/Qwen3-0.6B'
        lock,_=check();source='examples/scripts/nemo_gym/train_multi_environment.py'
        self.upstream_source_sha256=lock['files'][source]
        self.functions=runpy.run_path(str(ROOT/'upstream/trl'/source),run_name='nemo_fixture_helpers')
        self.log=(output/'environment-client.log').open('w')
        self.proc=subprocess.Popen([str(python),str(Path(__file__).with_name('nemo_worker.py')),'--config',str(config),
            '--model-endpoint',endpoint,'--output',str(output/'environment')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,env=env,bufsize=1)
        ready=json.loads(self.proc.stdout.readline())
        if not ready.get('ready') or ready.get('source_commit')!=self.source_commit:raise RuntimeError('Gym source/startup mismatch')
        self.agent_url=ready['agent_url']
        # Observe actual HTTP responses before the unmodified parser consumes
        # them. Rejected/empty service responses may never become training data.
        original=self.functions['call_nemo_gym_agents']
        async def checked(*args,**kwargs):
            responses=await original(*args,**kwargs)
            if len(responses)!=2:raise RuntimeError('unexpected Gym rollout count')
            for index,response in enumerate(responses):
                if any(response.get(k) for k in ('error','mask_sample','failure_kind','failure_reason')):
                    raise RuntimeError('Gym rejected a rollout')
                if response.get('reward')!=(1. if index==0 else 0.):raise RuntimeError('Gym reward branch differs')
                if index==0 and not any(x.get('type')=='function_call_output' and 'weather_description' in x.get('output','') for x in response['response']['output']):
                    raise RuntimeError('real weather tool result missing')
            (self.output/('gym-response-'+str(len(self.records))+'.json')).write_text(json.dumps(responses,indent=2)+'\n')
            return responses
        self.functions['nemo_gym_rollout_func'].__globals__['call_nemo_gym_agents']=checked
    def __call__(self,prompts,trainer):
        if len(prompts)!=2:raise RuntimeError('fixture requires one two-rollout group')
        from datasets import Dataset
        args=copy.copy(trainer.args)
        # GRPO 0.29.1 supplies already repeated rows. The example helper itself
        # repeats rows again, so its request adapter gets one rollout per row.
        # The actual trainer retains num_generations=2 and its original loss.
        args.num_generations=1;args.num_generations_eval=1
        args.agent_servers={'example_single_tool_call_simple_agent':self.agent_url}
        args.request_timeout=180.;args.temperature=0.;args.top_p=1.
        items=[]
        for row in self.items:
            item=copy.deepcopy(row);item['agent_ref']={'name':'example_single_tool_call_simple_agent'}
            items.append({'metadata':json.dumps(item)})
        proxy=SimpleNamespace(args=args,model=trainer.model,processing_class=trainer.processing_class,
            train_dataset=Dataset.from_list(items),eval_dataset=None,log=trainer.log)
        result=self.functions['nemo_gym_rollout_func'](['0','1'],proxy)
        self.records.append(result)
        if self.project_tiny_vocab:
            return self._encode_tiny_vocab(result)
        return result

    @staticmethod
    def _encode_tiny_vocab(result):
        # Preserve each distinct source token in this group with a fixed-width
        # base-six code using IDs 4..9. Keep a prompt suffix and every generated
        # token. The external policy's logprobs belong to its own vocabulary.
        prompts = [tokens[-16:] for tokens in result['prompt_ids']]
        completions = result['completion_ids']
        vocabulary = sorted({token for row in prompts + completions for token in row})
        if len(vocabulary) > 6 ** 3:
            raise ValueError('rollout exceeds the compact token inventory')
        codes = {token: (4 + index // 36, 4 + index // 6 % 6, 4 + index % 6)
                 for index, token in enumerate(vocabulary)}

        def encode(rows):
            return [[digit for token in row for digit in codes[token]] for row in rows]

        return {**result, 'prompt_ids': encode(prompts), 'completion_ids': encode(completions),
                'env_mask': [[value for value in row for _ in range(3)] for row in result['env_mask']],
                'logprobs': None}
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write('{"op":"close"}\n');self.proc.stdin.flush();self.proc.wait(timeout=30)
        self.log.close()
        # Stable token/score/mask trace; service request IDs and timestamps are
        # retained in raw responses but are not numerical comparison inputs.
        payload=json.dumps(self.records,sort_keys=True)
        (self.output/'environment-trajectories.json').write_text(payload+'\n')
        return hashlib.sha256(payload.encode()).hexdigest()
