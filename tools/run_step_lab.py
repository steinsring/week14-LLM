import argparse,copy,hashlib,json,math,os,sys,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader,TensorDataset,Subset
sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
sys.path.insert(0,str(args.repo/'src'))
from model import GPTModel
from bpe import BPETokenizer
from train import generate
torch.set_num_threads(8)
device='cuda' if torch.cuda.is_available() else 'cpu'
args.out.mkdir(parents=True,exist_ok=False)
tok=BPETokenizer().load(args.data/'vocab.json')
cfg=dict(vocab_size=5000,context_length=128,emb_dim=256,n_heads=8,n_layers=6,drop_rate=.1,qkv_bias=False)
torch.manual_seed(42);initial=GPTModel(cfg).state_dict()
initial_hash=hashlib.sha256(b''.join(v.numpy().tobytes() for v in initial.values())).hexdigest()
def ds(name):
 ids=torch.load(args.data/f'{name}.pt',weights_only=True)['token_ids'];w=ids.unfold(0,129,128)
 return TensorDataset(w[:,:-1].contiguous(),w[:,1:].contiguous())
train_ds,val_ds=ds('train'),ds('val')
te=DataLoader(Subset(train_ds,range(160)),batch_size=16)
ve=DataLoader(val_ds,batch_size=16)
small_val=DataLoader(Subset(val_ds,range(64)),batch_size=16)
texts=['이 영화는 정말 재미있다.','너무 지루하고 재미없었다.','기대하고 봤다가 실망했다.']
probe_ids=[tok.encode(t) for t in texts]
def label(i):
 b=tok.id_to_token[i]
 try:return b.decode('utf-8').replace(' ','·').replace('\n','↵')
 except UnicodeDecodeError:return 'byte '+b.hex()
def pack(t):return t.detach().cpu().float().round(decimals=6).tolist()
data=dict(meta=dict(config=cfg,parameters=sum(p.numel() for p in GPTModel(cfg).parameters()),train_windows=len(train_ds),val_windows=len(val_ds),train_eval_windows=160,batch_size=16,steps_per_epoch=len(train_ds)//16,epochs=4,seed=42,initial_state_sha256=initial_hash,device=device,gpu=torch.cuda.get_device_name() if device=='cuda' else None,
                   protocol='2x2 factorial: heads 1/8 and dropout 0/.1. Identical initial state, independent per-epoch shuffle seed, same optimizer and 4 epochs. Dropout changes all model dropout sites. Evaluation in eval mode. One seed only.'),
          probes=[dict(text=t,ids=ids,labels=[label(i) for i in ids]) for t,ids in zip(texts,probe_ids)],runs=[])
def write():
 tmp=args.out/'data.json.tmp';tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8');tmp.replace(args.out/'data.json')
@torch.no_grad()
def loss(model,loader):
 total=0;n=0
 for x,y in loader:
  x,y=x.to(device),y.to(device);total+=torch.nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten(),reduction='sum').item();n+=y.numel()
 return total/n
started=time.perf_counter()
for heads,drop in [(8,0.),(8,.1),(1,0.),(1,.1)]:
 key=f'h{heads}_d{int(drop*100):02d}';rcfg=dict(cfg,n_heads=heads,drop_rate=drop)
 model=GPTModel(rcfg).to(device);model.load_state_dict(initial)
 assert all(torch.equal(v.cpu(),initial[k]) for k,v in model.state_dict().items())
 opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.1)
 run=dict(key=key,heads=heads,dropout=drop,config=rcfg,history=[]);data['runs'].append(run)
 @torch.no_grad()
 def capture(step, epoch_end=False):
  cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []
  model.eval();fraction=step/347
  measured=step==0 or step%100==0 or epoch_end
  full=step==0 or epoch_end
  previous=run['history'][-1] if run['history'] else {}
  train_value=loss(model,te) if measured else previous.get('train_loss')
  val_value=loss(model,small_val) if measured else previous.get('val_loss')
  full_value=loss(model,ve) if full else previous.get('full_val_loss')
  rec=dict(step=step,epoch=fraction,measured=measured,full_measured=full,evaluation_step=step if measured else previous.get('evaluation_step'),full_evaluation_step=step if full else previous.get('full_evaluation_step'),train_loss=train_value,val_loss=val_value,full_val_loss=full_value,probes=[])
  for pi,ids in enumerate(probe_ids):
   x=torch.tensor([ids],device=device);att_inputs={};ff_inputs={}
   hooks=[]
   for bi,block in enumerate(model.trf_blocks):
    hooks.append(block.att.register_forward_pre_hook(lambda module,inputs,bi=bi:att_inputs.__setitem__(bi,inputs[0].detach())))
   hooks.append(model.trf_blocks[-1].ff.register_forward_pre_hook(lambda module,inputs:ff_inputs.__setitem__('x',inputs[0].detach())))
   logits=model(x)[0];probs=logits.softmax(-1)
   for h in hooks:h.remove()
   positions=[]
   for ti in range(len(ids)):
    values,indices=probs[ti].topk(8)
    item=dict(top=[dict(id=int(i),label=label(int(i)),prob=float(v)) for v,i in zip(values,indices)])
    if ti+1<len(ids):
     target=ids[ti+1];pr=float(probs[ti,target]);item['target']=dict(id=target,label=label(target),prob=pr,rank=int((probs[ti]>probs[ti,target]).sum())+1,loss=-math.log(pr))
    positions.append(item)
   attentions=[]
   for bi,block in enumerate(model.trf_blocks):
    _,w=block.att(att_inputs[bi],return_attention_weights=True)
    attentions.append(pack(w[0]))
   w=torch.tensor(attentions[-1]);g=torch.Generator().manual_seed(1234)
   mask=(torch.rand(w.shape,generator=g)>=drop).float()
   used=w*mask/(1-drop)
   assert torch.allclose(w.sum(-1),torch.ones_like(w.sum(-1)),atol=1e-4)
   ffin=ff_inputs['x'][0];linear=model.trf_blocks[-1].ff.layers[0];z=torch.nn.functional.linear(ffin,linear.weight[:8],linear.bias[:8]);a=model.trf_blocks[-1].ff.layers[1](z)
   record=dict(positions=positions,attention=attentions,dropout_demo=dict(pre=attentions[-1],used=pack(used),seed=1234),
               ff=dict(inputs=pack(ffin),weights=pack(linear.weight[:8]),bias=pack(linear.bias[:8]),z=pack(z),activation=pack(a)))
   record['prompt']=tok.decode(ids[:min(4,len(ids))])
   if full:
    generated=generate(model,torch.tensor([ids[:min(4,len(ids))]],device=device),30,128,temperature=0.)
    record['generated']=tok.decode(generated[0].tolist());record['generation_step']=step
   else:
    record['generated']=previous['probes'][pi]['generated'];record['generation_step']=previous['probes'][pi]['generation_step']
   rec['probes'].append(record)
  run['history'].append(rec)
  if full:write()
  torch.set_rng_state(cpu_rng)
  if device=='cuda':torch.cuda.set_rng_state_all(gpu_rng)
  model.train()
  if measured:print(f'{key} step={step}/1388 epoch={fraction:.3f} subset_val={val_value:.4f} full_val={full_value:.4f} elapsed={time.perf_counter()-started:.1f}s',flush=True)
 capture(0)
 global_step=0
 for epoch in range(1,5):
  torch.manual_seed(1000+epoch);torch.cuda.manual_seed_all(1000+epoch)
  generator=torch.Generator().manual_seed(2000+epoch)
  loader=DataLoader(train_ds,batch_size=16,shuffle=True,drop_last=True,generator=generator)
  model.train()
  for x,y in loader:
   x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
   l=torch.nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten())
   if not torch.isfinite(l):raise RuntimeError('Nonfinite training loss')
   l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   global_step+=1
   capture_now=(global_step<=100 and global_step%5==0) or (global_step>100 and global_step%20==0) or global_step%347==0
   if capture_now:capture(global_step,epoch_end=global_step%347==0)
 checkpoint=args.out/f'{key}_epoch4.pth'
 torch.save(dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),completed_epochs=4,config=rcfg,seed=42),checkpoint)
 restored=torch.load(checkpoint,map_location=device,weights_only=True);verify=GPTModel(rcfg).to(device);verify.load_state_dict(restored['model_state_dict']);verify.eval()
 assert abs(loss(verify,ve)-run['history'][-1]['full_val_loss'])<1e-5
 run['checkpoint_reload_verified']=True;write();del model,opt,verify,restored;torch.cuda.empty_cache()
data['meta']['capture_schedule']='0-100 every 5 steps; after 100 every 20 steps plus epoch ends. Subset validation 64 windows every 100 steps; full validation 495 windows at epoch ends.'
data['meta']['elapsed_seconds']=time.perf_counter()-started;data['meta']['status']='complete';write()
print('ALL FOUR EXPERIMENTS COMPLETE',flush=True)
