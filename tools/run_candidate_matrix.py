"""Reuse immutable native trajectories while checking one pinned candidate."""
import argparse
import faulthandler
import gc
from pathlib import Path
import sys
import traceback
import training_parity
import training_vlm
import training_ppo
import training_online_edges
import training_environment

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference-root',type=Path,required=True)
p.add_argument('--edge-reference',type=Path,required=True)
p.add_argument('--environment-reference',type=Path,required=True)
p.add_argument('--environment-python',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('algorithms',nargs='+');a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
faulthandler.dump_traceback_later(180,repeat=True)
failed=0
for algorithm in a.algorithms:
    reference=a.reference_root
    module=training_parity
    if algorithm in ('nash_md','rloo'):
        reference=a.edge_reference;module=training_online_edges
    elif algorithm in ('sft_vlm','dpo_vlm','mpo'):module=training_vlm
    elif algorithm=='ppo':module=training_ppo
    elif algorithm=='openenv':
        reference=a.environment_reference;module=training_environment
    native=reference/(algorithm+'-torch')
    if not (native/'arrays.npz').is_file():raise FileNotFoundError(native/'arrays.npz')
    link=a.output/(algorithm+'-torch')
    if not link.exists():link.symlink_to(native,target_is_directory=True)
    sys.argv=['candidate','--backend','jittor','--algorithm',algorithm,
              '--output',str(a.output/(algorithm+'-jittor')),'--initial',str(reference/(algorithm+'-initial.npz'))]
    if algorithm=='openenv':sys.argv+=['--environment-python',str(a.environment_python)]
    print('BATCH_START',algorithm,'jittor',flush=True)
    try:
        module.main();print('BATCH_PASS',algorithm,'jittor',flush=True)
    except Exception:
        traceback.print_exc();failed+=1;print('BATCH_FAIL',algorithm,'jittor',flush=True)
    gc.collect()
faulthandler.cancel_dump_traceback_later()
raise SystemExit(int(failed>0))
