import json,math,sys
from pathlib import Path
import torch
from itertools import accumulate
sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
repo,old,new=map(Path,sys.argv[1:4]);sys.path.insert(0,str(repo/'src'))
from model import GPTModel
from bpe import BPETokenizer
torch.set_num_threads(8)
boundary_sets=[]
for vp,ip in [(repo/'data/nsmc_bpe_vocab_basic.json',repo/'data/token_cache/basic_val.pt'),(new/'vocab.json',new/'val.pt')]:
 t=BPETokenizer().load(vp);v=torch.load(ip,weights_only=True)['token_ids']
 boundary_sets.append(set(accumulate(len(t.id_to_token[int(i)]) for i in v[:1024])))
common_start=min(b for b in boundary_sets[0]&boundary_sets[1] if b>=128)
results=[]
for name,cp_path,tok_path,ids_path in [
 ('Basic 3k / 2.95M',old/'basic_latest_ckpt.pth',repo/'data/nsmc_bpe_vocab_basic.json',repo/'data/token_cache/basic_val.pt'),
 ('Expanded Basic 5k / 7.33M (epoch 10)',new/'basic_latest_ckpt.pth',new/'vocab.json',new/'val.pt'),
 ('Expanded Basic 5k / 7.33M (best epoch 8)',new/'basic_best_ckpt.pth',new/'vocab.json',new/'val.pt')]:
 cp=torch.load(cp_path,map_location='cpu',weights_only=True)
 assert cp['completed_epochs'] in (8,10)
 tok=BPETokenizer().load(tok_path)
 ids=torch.load(ids_path,map_location='cpu',weights_only=True)['token_ids']
 raw=b''.join(tok.id_to_token[int(i)] for i in ids)
 assert raw==(new/'val.txt').read_bytes()
 full_ids=ids
 prefix=list(accumulate(len(tok.id_to_token[int(i)]) for i in ids[:1024]))
 offset=prefix.index(common_start)+1
 ids=ids[offset-1:]
 model=GPTModel(cp['config']).cuda();model.load_state_dict(cp['model_state_dict']);model.eval()
 # Continuous stream: score every next token, including the final partial window.
 windows=[]
 for start in range(0,len(ids)-1,128):
  windows.append(ids[start:min(start+129,len(ids))])
 total=0.;tokens=0
 with torch.no_grad():
  for start in range(0,len(windows),16):
   batch=windows[start:start+16]
   # Only the last window may be partial. Process equal lengths together.
   for length in sorted(set(len(w) for w in batch)):
    b=torch.stack([w for w in batch if len(w)==length]).cuda()
    y=b[:,1:]
    total+=torch.nn.functional.cross_entropy(model(b[:,:-1]).flatten(0,1),y.flatten(),reduction='sum').item()
    tokens+=y.numel()
 byte_count=sum(len(tok.id_to_token[int(i)]) for i in ids[1:])
 result=dict(name=name,epochs=cp['completed_epochs'],parameters=sum(p.numel() for p in model.parameters()),
             vocab_size=len(tok),scored_tokens=tokens,scored_bytes=byte_count,
             omitted_initial_bytes=common_start,
             nats_per_token=total/tokens,bits_per_byte=total/math.log(2)/byte_count)
 print(json.dumps(result,ensure_ascii=False),flush=True);results.append(result)
 # Reproduce the recorded epoch-end window metric after reload.
 full=full_ids.unfold(0,129,128);window_total=0
 with torch.no_grad():
  for start in range(0,len(full),16):
   b=full[start:start+16].cuda()
   window_total+=torch.nn.functional.cross_entropy(model(b[:,:-1]).flatten(0,1),b[:,1:].flatten(),reduction='sum').item()
 observed=window_total/(len(full)*128)
 assert abs(observed-cp['metrics'][-1]['val_loss'])<1e-5
 del model,cp
 torch.cuda.empty_cache()
payload=dict(protocol=f'Exactly the same validation raw-byte suffix after common byte boundary {common_start}; eval mode; nonoverlapping 128-token context windows; all suffix tokens including final partial window. Each window has a preceding token as context.',
             caveat='Vocabulary and model size change together; equal epochs do not imply equal optimizer updates, FLOPs or raw-byte context length.',results=results)
(new/'comparison.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
print('Both checkpoints reloaded and epoch-end validation losses reproduced.',flush=True)
