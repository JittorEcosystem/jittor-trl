"""Check that the real Catch service honors repeated seeds, including zero."""
import argparse
import json
from pathlib import Path
from environment_rollout import OpenEnvRollout
p=argparse.ArgumentParser();p.add_argument('--python',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
worker=OpenEnvRollout(None,a.python,a.output)
try:
    episodes=[]
    for seed in (0,1,0,1):
        result=worker.request(op='reset',seed=seed);episode=[result]
        while not result['done']:
            result=worker.request(op='step',action=0);episode.append(result)
        episodes.append(episode)
    assert episodes[0]==episodes[2] and episodes[1]==episodes[3]
    assert all(len(e)==10 and e[-1]['reward'] in (-1,1) for e in episodes)
    (a.output/'seed-check.json').write_text(json.dumps(dict(status='passed',seeds=[0,1,0,1],episodes=episodes),indent=2)+'\n')
finally:worker.close()
