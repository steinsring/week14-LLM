"""Four fresh 5-epoch Basic comparisons. Original source modules stay unchanged."""
import argparse, hashlib, json, math, os, sys, time, gc
from pathlib import Path
import numpy as np
import torch
sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(a.repo/'src'))
from bpe import BPETokenizer,merge_pair
from configs import BASIC_CONFIG
from model import GPTModel
from train import generate
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available(),'CUDA GPU required'
started=time.perf_counter()
def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def log(s):print(s,flush=True)
data=a.out/'dataset';data.mkdir(exist_ok=True)
tokenizers={3000:BPETokenizer().load(a.repo/'data/nsmc_bpe_vocab_basic.json')}
ids={3000:{n:torch.load(a.repo/f'data/token_cache/basic_{n}.pt',weights_only=True)['token_ids'].numpy().copy() for n in ['train','val']}}
raw={}
for n in ['train','val']:
    payload=torch.load(a.repo/f'data/token_cache/basic_{n}.pt',weights_only=True)
    raw[n]=b''.join(tokenizers[3000].id_to_token[int(i)] for i in ids[3000][n])
    assert hashlib.sha256(raw[n]).hexdigest()==payload['fingerprint']['text_sha256']
    (data/f'{n}.txt').write_bytes(raw[n])
tokenizers[3000].save(data/'vocab_3000.json')

def merge_fast(seq,x,y,new):
    hits=np.flatnonzero((seq[:-1]==x)&(seq[1:]==y))
    if not len(hits):return seq
    if x==y:
        keep=[];prev=-2
        for h in hits:
            if h>prev+1:keep.append(h);prev=h
        hits=np.array(keep,dtype=np.int64)
    result=seq.copy();result[hits]=new
    keep=np.ones(len(seq),dtype=bool);keep[hits+1]=False
    return result[keep]

vpath=data/'vocab_10000.json'
if vpath.exists():
    tokenizers[10000]=BPETokenizer().load(vpath)
    ids[10000]={n:torch.load(data/f'v10000_{n}.pt',weights_only=True)['token_ids'].numpy() for n in ['train','val']}
else:
    # Extend the existing deterministic 3k BPE on the SAME training bytes only.
    tok=BPETokenizer().load(a.repo/'data/nsmc_bpe_vocab_basic.json')
    seqs={n:x.copy() for n,x in ids[3000].items()}
    for seq,pair in [([5,5,5,5,5],(5,5)),([1,2,1,2,1],(1,2))]:
        assert merge_fast(np.array(seq),*pair,99).tolist()==merge_pair(seq,pair,99)
    while len(tok)<10000:
        pairs=seqs['train'][:-1]*10000+seqs['train'][1:]
        keys,counts=np.unique(pairs,return_counts=True);ix=int(np.argmax(counts))
        assert counts[ix]>=2
        x,y=divmod(int(keys[ix]),10000);new=len(tok)
        value=tok.id_to_token[x]+tok.id_to_token[y]
        tok.id_to_token[new]=value;tok.token_to_id[value]=new;tok.merges.append((x,y))
        for n in seqs:seqs[n]=merge_fast(seqs[n],x,y,new)
        if len(tok)%500==0:log(f'BPE {len(tok)}/10000, elapsed={time.perf_counter()-started:.1f}s')
    tok.vocab_size=10000;tok.save(vpath)
    tokenizers[10000]=tok;ids[10000]=seqs
    for n,seq in seqs.items():torch.save({'token_ids':torch.from_numpy(seq.copy())},data/f'v10000_{n}.pt')
    for text in ['이 영화는 정말 재미있다.','기대하고 봤다가 실망했어요.','한글 English 123 !?']:
        seq=np.array(tokenizers[3000].encode(text),dtype=np.int64)
        for rank,(x,y) in enumerate(tok.merges[2740:],start=3000):seq=merge_fast(seq,x,y,rank)
        assert seq.tolist()==tok.encode(text)
for v,tok in tokenizers.items():
    assert len(tok)==v
    for n in raw:assert b''.join(tok.id_to_token[int(i)] for i in ids[v][n])==raw[n]
    torch.save({'token_ids':torch.from_numpy(ids[v]['train'].copy())},data/f'v{v}_train.pt')
    torch.save({'token_ids':torch.from_numpy(ids[v]['val'].copy())},data/f'v{v}_val.pt')

# Score an exactly identical byte suffix, with one preceding context token.
boundaries={v:np.cumsum([len(tok.id_to_token[int(i)]) for i in ids[v]['val']]) for v,tok in tokenizers.items()}
common=min(x for x in set(boundaries[3000][:1024])&set(boundaries[10000][:1024]) if x>=128)
eval_ids={v:torch.from_numpy(seq['val'][int(np.searchsorted(boundaries[v],common)):].copy()).long().cuda() for v,seq in ids.items()}
scored_bytes=len(raw['val'])-int(common)
assert all(sum(len(tokenizers[v].id_to_token[int(i)]) for i in x.cpu()[1:])==scored_bytes for v,x in eval_ids.items())
experiments=[('v3000_p3m',3000,192,4,6),('v3000_p10m',3000,336,6,6),('v10000_p3m',10000,128,2,4),('v10000_p10m',10000,256,6,8)]
meta=dict(gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__),epochs=5,seed=42,
    context_length=128,batch_size=16,learning_rate=.0003,weight_decay=.1,grad_clip=1.,precision='FP32, TF32 disabled',
    backend='Original project eager Attention, LayerNorm and GELU; no AMP/SDPA substitutions',
    training='fresh random initialization; AdamW; shuffled nonoverlapping 128-token windows; drop_last=True',
    evaluation='epoch-end, eval mode; train first 160 windows; validation same raw-byte suffix, all tokens incl. final partial window; 128-token windows with one preceding token',
    common_validation_start_byte=int(common),scored_validation_bytes=scored_bytes,
    raw_sha256={n:hashlib.sha256(b).hexdigest() for n,b in raw.items()},
    tokenizer='10k extends original 3k deterministic byte BPE using training text only',
    caveat='Equal epochs do not mean equal updates/FLOPs or equal byte context. To match parameter budgets, width/depth also differ. Token loss/perplexity across vocabularies are not directly comparable; use bits/byte.',
    prompts=['이 영화는 정말','기대하고 봤다가','너무 지루하고'])
result=dict(meta=meta,runs=[])
write(a.out/'results.json',result)
for key,v,c,l,h in experiments:
    folder=a.out/key;folder.mkdir(exist_ok=True)
    metrics_path=folder/'metrics.json'
    if metrics_path.exists():
        old=json.loads(metrics_path.read_text(encoding='utf-8'))
        if old.get('complete'):
            result['runs'].append(old);write(a.out/'results.json',result);continue
        raise RuntimeError(f'Incomplete previous run exists: {folder}; do not overwrite')
    gc.collect();torch.cuda.empty_cache();torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    cfg=dict(BASIC_CONFIG,vocab_size=v,emb_dim=c,n_layers=l,n_heads=h)
    model=GPTModel(cfg).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.1)
    count=sum(p.numel() for p in model.parameters())
    stream=torch.from_numpy(ids[v]['train'].copy()).long().cuda()
    windows=stream.unfold(0,129,128);steps=len(windows)//16
    run=dict(key=key,config=cfg,parameters=count,train_tokens=len(stream),train_windows=len(windows),steps_per_epoch=steps,history=[])
    log(f'START {key}: {count:,} parameters, {steps} steps/epoch')
    write(a.out/'status.json',dict(state='training',run=key,epoch=0,steps_per_epoch=steps))
    run_started=time.perf_counter();best=float('inf')
    @torch.no_grad()
    def observe(epoch):
        model.eval()
        total=torch.zeros((),device='cuda',dtype=torch.float64);n=0
        for start in range(0,min(160,len(windows)),16):
            b=windows[start:min(start+16,160)]
            total+=torch.nn.functional.cross_entropy(model(b[:,:-1]).flatten(0,1),b[:,1:].flatten(),reduction='sum').double();n+=b[:,1:].numel()
        train_loss=total.item()/n
        val=eval_ids[v];full=val.unfold(0,129,128)
        total.zero_();nt=0
        for start in range(0,len(full),16):
            b=full[start:start+16]
            total+=torch.nn.functional.cross_entropy(model(b[:,:-1]).flatten(0,1),b[:,1:].flatten(),reduction='sum').double();nt+=b[:,1:].numel()
        rem=(len(val)-1)%128
        if rem:
            b=val[(len(full)*128):].unsqueeze(0)
            total+=torch.nn.functional.cross_entropy(model(b[:,:-1]).flatten(0,1),b[:,1:].flatten(),reduction='sum').double();nt+=rem
        assert nt==len(val)-1
        nll=total.item()
        samples=[]
        for prompt in meta['prompts']:
            x=torch.tensor([tokenizers[v].encode(prompt)],device='cuda')
            y=generate(model,x,40,128,temperature=0.)
            samples.append(dict(prompt=prompt,generated=tokenizers[v].decode(y[0].tolist())))
        r=dict(epoch=epoch,optimizer_steps=epoch*steps,train_loss=train_loss,val_loss=nll/nt,
            bits_per_byte=nll/math.log(2)/scored_bytes,perplexity=math.exp(nll/nt),scored_tokens=nt,scored_bytes=scored_bytes,
            elapsed_seconds=time.perf_counter()-run_started,samples=samples)
        run['history'].append(r);write(metrics_path,run);write(a.out/'results.json',dict(meta=meta,runs=result['runs']+[run]))
        log(f'{key} E{epoch}: train={train_loss:.5f}, val={r["val_loss"]:.5f}, bpb={r["bits_per_byte"]:.5f}, elapsed={r["elapsed_seconds"]:.1f}s')
        model.train();return r
    observe(0)
    for epoch in range(1,6):
        model.train();order=torch.randperm(len(windows),device='cpu').cuda()
        epoch_start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for step in range(steps):
            b=windows[order[step*16:(step+1)*16]]
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(b[:,:-1]).flatten(0,1),b[:,1:].flatten())
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if (step+1)%100==0:
                log(f'{key} E{epoch}/5 {step+1}/{steps} steps, {time.perf_counter()-epoch_start:.1f}s')
                write(a.out/'status.json',dict(state='training',run=key,epoch=epoch,step=step+1,steps_per_epoch=steps))
        torch.cuda.synchronize();train_seconds=time.perf_counter()-epoch_start
        peak=torch.cuda.max_memory_allocated()/2**20
        r=observe(epoch);r.update(train_seconds=train_seconds,tokens_per_second=steps*16*128/train_seconds,peak_allocated_mib=peak)
        assert math.isfinite(r['val_loss']) and math.isfinite(r['train_loss'])
        payload=dict(model_state_dict=model.state_dict(),config=cfg,completed_epochs=epoch,parameters=count,metrics=r)
        torch.save(payload,folder/f'epoch_{epoch}.pth')
        if r['bits_per_byte']<best:
            best=r['bits_per_byte'];torch.save(payload,folder/'best.pth')
        if epoch==5:torch.save(dict(**payload,optimizer_state_dict=opt.state_dict(),torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all()),folder/'latest.pth')
        write(metrics_path,run)
    run['complete']=True;write(metrics_path,run);result['runs'].append(run);write(a.out/'results.json',result)
    del model,opt,stream,windows,order,b,loss,payload
result['complete']=True;result['elapsed_seconds']=time.perf_counter()-started
write(a.out/'results.json',result);write(a.out/'status.json',dict(state='complete',elapsed_seconds=result['elapsed_seconds']))
log('ALL FOUR EXPERIMENTS COMPLETE')
