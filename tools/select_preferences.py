"""Recreate the shared 30-pair RewardTrainer fixture from local UltraFeedback train_prefs."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "qwen", "gemma", "smol", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = args.parquet
    if not __debug__:
        raise RuntimeError("Selection requires assertions")
    digest=hashlib.sha256()
    with data.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):digest.update(chunk)
    assert digest.hexdigest()=='0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8'
    tokens={k:AutoTokenizer.from_pretrained(getattr(args,k),local_files_only=True,trust_remote_code=False) for k in ('qwen','gemma','smol')}
    selected=[]
    for idx,r in enumerate(next(pq.ParquetFile(data).iter_batches(batch_size=1024,use_threads=False)).to_pylist()):
        if not r['score_chosen']>r['score_rejected'] or not r['chosen'][0]==r['rejected'][0]:continue
        pair={k:r[k] for k in ('chosen','rejected')}
        if any(len(msgs)!=2 or len(msgs[1]['content'])>1600 for msgs in pair.values()):continue
        lengths={}
        for k,t in tokens.items():
            def encode(row):
                texts=[m['content'].strip() for m in row]
                if k=='smol':
                    row=[dict(role=m['role'],content=[dict(type='text',text=m['content'])]) for m in row]
                rendered=t.apply_chat_template(row,tokenize=False)
                assert all(text in rendered for text in texts)
                return t.apply_chat_template(row,tools=None,return_dict=True)['input_ids']
            ids=[encode(row) for row in pair.values()]
            lengths[k]=list(map(len,ids))
            if ids[0]==ids[1]:break
        if len(lengths)!=3 or ids[0]==ids[1]:continue
        if all(96<=max(v)<=256 and min(v)>=32 for v in lengths.values()):
            selected.append(dict(idx=idx,prompt_id=r['prompt_id'],lengths=lengths,pair=pair))
        if len(selected)==30:break
    assert len(selected)==30 and len(set(x['prompt_id'] for x in selected))==30
    out=args.output
    meta=dict(dataset='HuggingFaceH4/ultrafeedback_binarized',split='train_prefs',sha256=digest.hexdigest(),rows=selected)
    payload=json.dumps(meta,ensure_ascii=False,sort_keys=True).encode()
    if hashlib.sha256(payload).hexdigest()!='5d78ac70cc0d4147cee25596e3d8bb08ee82663a67d7a5f942fa502103de30f4':
        raise ValueError('Selection or tokenizer versions differ')
    with out.open('xb') as stream:stream.write(payload)
    print(hashlib.sha256(out.read_bytes()).hexdigest())
    for k in tokens:
        sizes=[max(x['lengths'][k]) for x in selected]
        print(k,min(sizes),max(sizes),sum(sizes))


if __name__ == "__main__":
    main()
