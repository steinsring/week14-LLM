import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
repo,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'src'))
from bpe import BPETokenizer,merge_pair
tok=BPETokenizer().load(repo/'data/nsmc_bpe_vocab_basic.json')
payloads={name:torch.load(repo/f'data/token_cache/basic_{name}.pt',weights_only=True) for name in ['train','val']}
old_vocab={'tokens':[(i,list(b)) for i,b in sorted(tok.id_to_token.items())],'merges':tok.merges}
old_hash=hashlib.sha256(json.dumps(old_vocab,separators=(',',':')).encode()).hexdigest()
for name,p in payloads.items():
    assert p['fingerprint']['tokenizer_sha256']==old_hash
    raw=b''.join(tok.id_to_token[int(i)] for i in p['token_ids'])
    assert hashlib.sha256(raw).hexdigest()==p['fingerprint']['text_sha256']
    (out/f'{name}.txt').write_bytes(raw)
train=payloads['train']['token_ids'].numpy().astype(np.int64)
val=payloads['val']['token_ids'].numpy().astype(np.int64)

def merge_fast(ids,a,b,new):
    hits=np.flatnonzero((ids[:-1]==a)&(ids[1:]==b))
    if not len(hits):return ids
    if a==b:
        # In runs of identical IDs, consume disjoint pairs from the left.
        keep=[];prev=-2
        for h in hits:
            if h>prev+1:keep.append(h);prev=h
        hits=np.asarray(keep,dtype=np.int64)
    result=ids.copy();result[hits]=new
    mask=np.ones(len(ids),dtype=bool);mask[hits+1]=False
    return result[mask]

for ids,pair in [([5,5,5],(5,5)),([5,5,5,5,5],(5,5)),([1,2,1,2,3],(1,2)),([1,1,2,1,1,1],(1,1))]:
    assert merge_fast(np.array(ids),*pair,99).tolist()==merge_pair(ids,pair,99)
started=time.perf_counter()
while len(tok)<5000:
    # Fixed base preserves lexicographic ID order, including tie breaking.
    pairs=train[:-1]*5000+train[1:]
    keys,counts=np.unique(pairs,return_counts=True)
    k=int(np.argmax(counts))
    if counts[k]<2:raise RuntimeError('Insufficient repeated pairs')
    a,b=divmod(int(keys[k]),5000);new=len(tok)
    value=tok.id_to_token[a]+tok.id_to_token[b]
    tok.id_to_token[new]=value;tok.token_to_id[value]=new;tok.merges.append((a,b))
    train=merge_fast(train,a,b,new);val=merge_fast(val,a,b,new)
    if len(tok)%100==0:print(f'vocab={len(tok)}/5000 train_tokens={len(train)} elapsed={time.perf_counter()-started:.1f}s',flush=True)
tok.vocab_size=5000;tok.save(out/'vocab.json')
for name,ids in [('train',train),('val',val)]:
    raw=b''.join(tok.id_to_token[int(i)] for i in ids)
    assert raw==(out/f'{name}.txt').read_bytes(),'BPE reconstruction mismatch'
    torch.save({'token_ids':torch.from_numpy(ids.copy())},out/f'{name}.pt')
# The extension must agree with the standard tokenizer's merge application.
for text in ['이 영화는 정말 재미있다','너무 지루하고 재미없어요','한글 English 123 !?']:
    original=BPETokenizer().load(repo/'data/nsmc_bpe_vocab_basic.json').encode(text)
    direct=np.array(original,dtype=np.int64)
    for i,(a,b) in enumerate(tok.merges[2740:],start=3000):direct=merge_fast(direct,a,b,i)
    assert direct.tolist()==tok.encode(text)
print('PREPARED vocabulary=5000; train/val bytes exactly preserved',flush=True)
