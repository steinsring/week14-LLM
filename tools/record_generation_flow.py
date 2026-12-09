import argparse,json,sys,time
from pathlib import Path
import torch
from torch.utils.data import TensorDataset,DataLoader
sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--lab',type=Path,required=True);args=p.parse_args()
sys.path.insert(0,str(args.repo/'src'))
from model import GPTModel
from bpe import BPETokenizer
torch.set_num_threads(8);device='cuda'
lab=json.loads((args.lab/'data.json').read_text(encoding='utf-8'))
tok=BPETokenizer().load(args.data/'vocab.json')
torch.manual_seed(42);initial=GPTModel(lab['meta']['config']).state_dict()
ids=torch.load(args.data/'train.pt',weights_only=True)['token_ids'];w=ids.unfold(0,129,128)
ds=TensorDataset(w[:,:-1].contiguous(),w[:,1:].contiguous())
schedule={s['step'] for s in lab['runs'][0]['history']}
prefixes=[p['ids'][:4] for p in lab['probes']];assert len({len(p) for p in prefixes})==1
def label(i):
 try:return tok.id_to_token[i].decode('utf-8').replace(' ','·').replace('\n','↵')
 except UnicodeDecodeError:return 'byte '+tok.id_to_token[i].hex()
result=dict(meta=dict(selection='argmax / greedy',new_tokens=30,description='Each selected token is appended to the exact previous input before the next model forward.',status='running'),runs=[])
started=time.perf_counter()
@torch.no_grad()
def record(model,step):
 model.eval();x=torch.tensor(prefixes,device=device);out=[dict(prefix_ids=p,prompt=tok.decode(p),choices=[]) for p in prefixes]
 # Batched prompts have equal length, so this is ordinary autoregressive decoding.
 for turn in range(30):
  logits=model(x)[:,-1,:];prob=logits.softmax(-1);next_id=logits.argmax(-1,keepdim=True)
  top_prob,top_id=prob.topk(5,dim=-1)
  for pi in range(len(prefixes)):
   chosen=int(next_id[pi,0]);assert chosen==int(top_id[pi,0])
   inp=x[pi].tolist()
   out[pi]['choices'].append(dict(id=chosen,label=label(chosen),prob=float(prob[pi,chosen]),
    input_ids=inp,input_text=tok.decode(inp),output_text=tok.decode(inp+[chosen]),
    top=[dict(id=int(i),label=label(int(i)),prob=float(v)) for v,i in zip(top_prob[pi],top_id[pi])]))
  x=torch.cat((x,next_id),dim=1)
 for pi,r in enumerate(out):
  for j,c in enumerate(r['choices']):
   assert c['input_ids']==prefixes[pi]+[v['id'] for v in r['choices'][:j]]
  assert r['choices'][-1]['output_text']==tok.decode(x[pi].tolist())
 model.train();return dict(step=step,probes=out)
for source in lab['runs']:
 model=GPTModel(source['config']).to(device);model.load_state_dict(initial)
 opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.1)
 run=dict(key=source['key'],history=[record(model,0)]);result['runs'].append(run)
 step=0
 for epoch in range(1,5):
  torch.manual_seed(1000+epoch);torch.cuda.manual_seed_all(1000+epoch)
  gen=torch.Generator().manual_seed(2000+epoch)
  loader=DataLoader(ds,batch_size=16,shuffle=True,drop_last=True,generator=gen)
  model.train()
  for x,y in loader:
   x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
   loss=torch.nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten());loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();step+=1
   if step in schedule:
    cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state_all()
    run['history'].append(record(model,step));torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(gpu)
  print(f'{source["key"]} epoch={epoch} traces={len(run["history"])} elapsed={time.perf_counter()-started:.1f}s',flush=True)
 # Replayed weights must reproduce the already saved trained model.
 old=torch.load(args.lab/f'{source["key"]}_epoch4.pth',map_location=device,weights_only=True)
 error=max(float((v-old['model_state_dict'][k]).abs().max()) for k,v in model.state_dict().items())
 assert error<1e-6,error
 run['replay_max_weight_error']=error
 (args.lab/'generation_traces.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
 del model,opt,old;torch.cuda.empty_cache()
result['meta'].update(status='complete',elapsed_seconds=time.perf_counter()-started)
(args.lab/'generation_traces.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
print('GENERATION FLOWS COMPLETE',flush=True)
