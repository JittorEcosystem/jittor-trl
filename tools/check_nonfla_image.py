"""Supplementary image training screens only. Never promote to text L4."""
import json
import math
from pathlib import Path
from statistics import median


def compare(folder):
    import numpy as np
    root=Path(folder)
    arms=('native','base','jittor')
    rows=[json.loads((root/a/'result.json').read_text()) for a in arms]
    ref=rows[0]
    def check(condition,message):
        if not condition:
            raise ValueError(message)
    times=[]
    errors={}
    check(ref['task'] in ('dpo','mpo') and 'pixel_values' in ref['inputs'],'missing image')
    for i,(arm,row) in enumerate(zip(arms,rows)):
        for key in ('inputs','hardware','checkpoint','task','model','scope','image_sha','image_shape','lr'):
            check(row[key]==ref[key],key)
        check(row['backend']==('jittor' if i else 'native') and row['nonfla'] is True
              and row['cuda_extension'] is (i==2),'arm')
        check(row['delta']['used']==0 and row['adapter_sha256'] is row['paired_dpo_sha256'] is None,'legacy')
        check(row.get('grid_compat',False)==ref.get('grid_compat',False),'mixed grid settings')
        if i and row.get('grid_compat'):
            g=row['delta']['patch_grid']
            check(g['grid']>0 and not g['fallback'],'grid compatibility missing')
        if row['model']=='gemma':
            from real_model_vision_trajectory import POSITION_COMMIT
            profile=row.get('position_profile') or {}
            check(profile==ref.get('position_profile') and profile.get('trl_source_commit')==POSITION_COMMIT
                  and profile.get('dpo_source_sha256')=='98b4a4568c81ef98d22a82bf35b9d0feae616bb22715f08ee3f4811a4ed32e6d'
                  and {'image_position_ids','mm_token_type_ids'}<=row['inputs'].keys(),'position profile')
        if row['model']=='qwen':
            check(row['delta']['original']>0,'no reference DeltaNet')
        if i:
            check(row['fallback_before']==row['fallback_after']==0,'backend fallback')
        t=row['step_seconds']
        check(row['warmup']==5 and row['iterations']==len(t)==10 and row['dtype']=='float32'
              and all(math.isfinite(x) and x>0 for x in t) and row['peak_allocated_bytes']>0,'timing')
        times.append(median(t)*1000)
        errors[arm]={}
        for key in ('initial','first_grad','final','references','training_loss'):
            def get(name,data):
                if key in ('references','training_loss'):
                    return np.asarray(data[key])
                x=np.load(root/name/(key+'.npy'),allow_pickle=False)
                check(x.dtype==np.float32 and x.size>0,key)
                return x
            a,b=get('native',ref),get(arm,row)
            check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),key)
            if key=='initial':
                check(np.array_equal(a,b),'initial weights')
            if key=='first_grad':
                check(np.any(b),'empty gradient')
            errors[arm][key]=int(np.count_nonzero(np.abs(a-b)>1e-5+1e-4*np.abs(a)))
    check(all("image_roster" not in row["delta"] for row in rows[:2]), "unexpected roster")
    roster = rows[2]["delta"].get("image_roster")
    if roster is not None:
        calls = rows[2]["delta"]["public_calls"]
        check(calls.get("stable_gradient_clear", 0) >= 15, "roster not used")
        check(roster["mode"]["unchanged"] > 0, "no mode reuse")
        check(roster["trainable"] == 1 and not roster["fallback"]
              and roster["hits"] == calls["stable_gradient_clear"], "invalid roster")
    reuse=rows[2]['delta'].get('vision_reuse')
    if reuse is not None:
        check(reuse['calls']>0 and reuse['images_saved']==reuse['calls'] and not reuse['fallback'],
              'expected one paired image per vision call')
        if 'trimmed_patches' in reuse:
            h,w=ref['image_shape'][:2]
            expected=ref['inputs']['image_position_ids'][0][1]-(h//16)*(w//16)
            check(expected>0 and reuse['trimmed_patches']==expected*reuse['calls']
                  and not reuse['untrimmed'],'incorrect trim count')
    if ref["status"] == "trajectory_only":
        from image_pair_trace import compare_trace
        check(all(row["status"] == "trajectory_only" for row in rows), "mixed trace")
        return dict(trajectory_only=True, trajectory_outside=compare_trace(root),
                    outside=errors, image_roster=roster, vision_reuse=reuse,
                    public_calls=rows[2]["delta"].get("public_calls", {}))
    check(all(row["status"] == "screening_completed" for row in rows), "mixed timing")
    return dict(screen_only=True,image_roster=roster,vision_reuse=reuse,ms=times,A_over_C=times[0]/times[2],B_over_C=times[1]/times[2],
                peak_C_over_A=rows[2]['peak_allocated_bytes']/ref['peak_allocated_bytes'],
                outside=errors,public_calls=rows[2]['delta'].get('public_calls',{}))


if __name__=='__main__':
    import sys
    print(json.dumps(compare(sys.argv[1]),indent=2))
