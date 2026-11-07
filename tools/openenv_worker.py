"""JSON-lines bridge to the real OpenEnv OpenSpiel service in its own venv."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--serve',type=int,metavar='PORT')
    a=p.parse_args()
    if a.serve is not None:
        import uvicorn
        from openenv.core.env_server.http_server import create_app
        from openspiel_env.models import OpenSpielAction, OpenSpielObservation, OpenSpielState
        from openspiel_env.server.openspiel_environment import OpenSpielEnvironment

        class SeededCatch(OpenSpielEnvironment):
            # The pinned OpenEnv implementation has a legacy reset() signature
            # and drops the client's seed. Only seed plumbing is adapted here;
            # observations, transitions and rewards remain the original game.
            def reset(self, seed=None, episode_id=None, **kwargs):
                if seed is None:
                    raise ValueError('the parity fixture requires an explicit seed')
                self._ospiel_env.seed(int(seed))
                return super().reset()

        app=create_app(SeededCatch,OpenSpielAction,OpenSpielObservation,
            env_name='openspiel_env',max_concurrent_envs=1,state_cls=OpenSpielState)
        uvicorn.run(app,host='127.0.0.1',port=a.serve)
        return
    if a.output is None:p.error('--output is required for the worker')
    a.output.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    log=(a.output/'server.log').open('w')
    server=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--serve',str(port)],
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    client=None
    try:
        import requests
        endpoint=f'http://127.0.0.1:{port}'
        for _ in range(90):
            if server.poll() is not None:raise RuntimeError('OpenEnv server exited')
            try:
                if requests.get(endpoint+'/health',timeout=2).status_code==200:break
            except requests.RequestException:pass
            time.sleep(1)
        else:raise TimeoutError('OpenEnv startup')
        from openspiel_env import OpenSpielEnv
        from openspiel_env.models import OpenSpielAction
        client=OpenSpielEnv(base_url=endpoint).sync()
        print(json.dumps({'ready':True}),flush=True)
        for line in sys.stdin:
            request=json.loads(line)
            if request['op']=='close':break
            if request['op']=='reset':state=client.reset(seed=request['seed'])
            elif request['op']=='step':state=client.step(OpenSpielAction(action_id=request['action'],game_name='catch'))
            else:raise ValueError('unsupported operation')
            print(json.dumps(dict(observation=state.observation.model_dump(),reward=state.reward,done=state.done)),flush=True)
    finally:
        if client is not None:client.close()
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
        log.close()

if __name__=='__main__':main()
