"""Keep native/candidate processes independent while sharing specialist imports."""
import argparse,faulthandler,gc,sys,traceback
from pathlib import Path
import training_vlm,training_ppo,training_parity
p=argparse.ArgumentParser();p.add_argument('--backend',choices=('torch','jittor'),required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('algorithms',nargs='+');a=p.parse_args()
faulthandler.dump_traceback_later(180,repeat=True);failed=0
for algorithm in a.algorithms:
    module=training_ppo if algorithm=='ppo' else training_vlm if algorithm in ('sft_vlm','dpo_vlm','mpo') else training_parity
    initial=a.output/(algorithm+'-initial.npz')
    print('BATCH_START',algorithm,a.backend,flush=True)
    sys.argv=['specialist','--backend',a.backend,'--algorithm',algorithm,'--output',str(a.output/(algorithm+'-'+a.backend)),'--initial',str(initial)]
    try:module.main();print('BATCH_PASS',algorithm,a.backend,flush=True)
    except Exception:traceback.print_exc();failed+=1;print('BATCH_FAIL',algorithm,a.backend,flush=True)
    gc.collect()
faulthandler.cancel_dump_traceback_later();raise SystemExit(int(failed>0))
