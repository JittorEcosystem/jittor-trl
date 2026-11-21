"""Live, deterministic Catch rollouts using the trainer's current CUDA policy."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

class OpenEnvRollout:
    action_base = 10
    observation_span = 24

    def __init__(self, torch, python, output):
        self.torch=torch;self.output=output;self.records=[]
        self.log=(output/'environment-client.log').open('w')
        env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','JITTOR_TORCH_SHIM')}
        env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        self.proc=subprocess.Popen([str(python),str(Path(__file__).with_name('openenv_worker.py')),'--output',str(output/'environment')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,env=env,bufsize=1)
        if json.loads(self.proc.stdout.readline())!={'ready':True}:raise RuntimeError('environment worker not ready')
    def request(self, **request):
        self.proc.stdin.write(json.dumps(request)+'\n');self.proc.stdin.flush()
        response=self.proc.stdout.readline()
        if not response:raise RuntimeError('OpenEnv worker exited; inspect environment-client.log')
        return json.loads(response)
    def __call__(self, prompts, trainer):
        torch=self.torch;model=trainer.model;device=trainer.accelerator.device
        if len(prompts)!=2:raise RuntimeError('this fixture requires one group of two rollouts')
        # Search deterministic seeds for both real terminal outcomes. Selection
        # is declared: this verifies positive/negative reward and environment
        # masks, not the policy's natural reward distribution or task quality.
        chosen={};attempts=[]
        was_training=model.training;model.eval()
        try:
            with torch.no_grad():
                for seed in range(32):
                    state=self.request(op='reset',seed=seed)
                    initial=[4,5,6,7];completion=[];mask=[];episode=[state]
                    for step in range(30):
                        if state['done']:break
                        grid=state['observation']['info_state']
                        # Encode the occupied grid positions into a documented
                        # bounded vocabulary. These are observation tokens,
                        # excluded from the policy loss by env_mask.
                        indices=[i for i,x in enumerate(grid) if x]
                        observation=[4+(i%self.observation_span) for i in indices] or [4+self.observation_span-1]
                        completion.extend(observation);mask.extend([0]*len(observation))
                        history=initial+completion
                        if len(history)>120:raise RuntimeError('episode exceeded context fixture')
                        ids=torch.tensor([history],device=device,dtype=torch.long)
                        logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1]
                        actions=state['observation']['legal_actions']
                        token_ids=torch.tensor([self.action_base+int(a) for a in actions],device=device,dtype=torch.long)
                        action=int(actions[int(logits.index_select(0,token_ids).argmax().item())])
                        completion.append(self.action_base+action);mask.append(1)
                        state=self.request(op='step',action=action)
                        episode.append(dict(action=action,**state))
                    if not state['done'] or state['reward'] not in (-1,1):raise RuntimeError('invalid terminal Catch result')
                    attempts.append(dict(seed=seed,episode=episode))
                    chosen.setdefault(state['reward'],(initial,completion,mask))
                    if set(chosen)=={-1,1}:break
        finally:model.train(was_training)
        if set(chosen)!={-1,1}:raise RuntimeError('did not obtain both real reward branches')
        self.records.append(attempts)
        ordered=[chosen[-1],chosen[1]]
        return dict(prompt_ids=[x[0] for x in ordered],completion_ids=[x[1] for x in ordered],
                    env_mask=[x[2] for x in ordered],logprobs=None,env_reward=[-1.,1.])
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write('{"op":"close"}\n');self.proc.stdin.flush()
            self.proc.wait(timeout=20)
        self.log.close()
        payload=json.dumps(self.records,sort_keys=True)
        (self.output/'environment-trajectories.json').write_text(payload+'\n')
        return hashlib.sha256(payload.encode()).hexdigest()
