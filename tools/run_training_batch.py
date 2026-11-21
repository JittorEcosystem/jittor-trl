"""Reuse imports within one backend; reference and candidate stay separate processes."""
import argparse
import faulthandler
import gc
from pathlib import Path
import sys
import traceback
import training_parity

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--backend',choices=('torch','jittor'),required=True)
p.add_argument('--device',choices=('cuda','ascend'),default='cuda')
p.add_argument('--output',type=Path,required=True)
p.add_argument('algorithms',nargs='+')
a=p.parse_args()
faulthandler.dump_traceback_later(180,repeat=True)
failed=0
consecutive=0
for algorithm in a.algorithms:
    initial=a.output/(algorithm+'-initial.npz')
    if a.backend=='jittor' and not initial.exists():
        print('SKIP_NO_REFERENCE',algorithm,flush=True);failed+=1;continue
    print('BATCH_START',algorithm,a.backend,flush=True)
    sys.argv=['training_parity','--backend',a.backend,'--device',a.device,'--algorithm',algorithm,
              '--output',str(a.output/(algorithm+'-'+a.backend)),'--initial',str(initial)]
    try:
        training_parity.main()
        consecutive=0
        print('BATCH_PASS',algorithm,a.backend,flush=True)
    except Exception:
        traceback.print_exc();failed+=1;consecutive+=1
        print('BATCH_FAIL',algorithm,a.backend,flush=True)
    gc.collect()
    if consecutive>=3:
        print('BATCH_STOP_CONSECUTIVE_FAILURES',flush=True);break
faulthandler.cancel_dump_traceback_later()
raise SystemExit(int(failed>0))
