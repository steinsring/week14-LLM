"""Resume the supplied Basic checkpoint without overwriting it."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace')
os.environ.setdefault('MPLBACKEND', 'Agg')
import torch
from torch.utils.data import DataLoader, TensorDataset

parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--target', type=int, default=10)
args = parser.parse_args()
sys.path.insert(0, str(args.repo / 'src'))
from bpe import BPETokenizer
from configs import BASIC_CONFIG, BASIC_TRAIN, assert_vocab_match
from model import GPTModel
from train import generate

torch.set_num_threads(min(8, os.cpu_count() or 1))
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
args.out.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
status_path = args.out / 'status.json'

def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

tok = BPETokenizer().load(args.repo / 'data/nsmc_bpe_vocab_basic.json')
assert_vocab_match(BASIC_CONFIG, tok)
vocab = {'tokens': [(i, list(b)) for i, b in sorted(tok.id_to_token.items())], 'merges': tok.merges}
tok_hash = hashlib.sha256(json.dumps(vocab, separators=(',', ':')).encode()).hexdigest()
ctx = BASIC_CONFIG['context_length']

def dataset(name):
    payload = torch.load(args.repo / f'data/token_cache/basic_{name}.pt', weights_only=True, map_location='cpu')
    assert payload['fingerprint']['tokenizer_sha256'] == tok_hash, 'Cache vocabulary mismatch'
    ids = payload['token_ids']
    assert ids.ndim == 1 and ids.dtype == torch.long and 0 <= ids.min() and ids.max() < len(tok)
    windows = ids.unfold(0, ctx + 1, ctx)
    return TensorDataset(windows[:, :-1].contiguous(), windows[:, 1:].contiguous())

train_ds, val_ds = dataset('train'), dataset('val')
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True)
train_eval = DataLoader(torch.utils.data.Subset(train_ds, range(min(160, len(train_ds)))), batch_size=16)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
model = GPTModel(BASIC_CONFIG).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=BASIC_TRAIN['learning_rate'], weight_decay=.1)
source = args.repo / 'data/basic_ckpt.pth'
cp = torch.load(source, map_location=device, weights_only=True)
model.load_state_dict(cp['model_state_dict'])
assert cp.get('optimizer_state_dict'), 'Cannot resume optimizer'
optimizer.load_state_dict(cp['optimizer_state_dict'])
steps = {int(s['step'].item() if isinstance(s['step'], torch.Tensor) else s['step']) for s in optimizer.state.values() if 'step' in s}
assert len(steps) == 1, f'Inconsistent optimizer steps: {steps}'
optimizer_steps = steps.pop()
completed = cp.get('completed_epochs')
if completed is None:
    assert optimizer_steps % len(train_loader) == 0, 'Checkpoint is not at an epoch boundary'
    completed = optimizer_steps // len(train_loader)
assert optimizer_steps == completed * len(train_loader), 'Epoch and optimizer step mismatch'
assert 0 <= completed < args.target
assert all(abs(g['lr'] - 3e-4) < 1e-12 for g in optimizer.param_groups)
del cp

meta = dict(config=BASIC_CONFIG, device=str(device), gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
            torch_version=str(torch.__version__), start_epoch=completed, target_epochs=args.target,
            train_windows=len(train_ds), val_windows=len(val_ds), train_eval_windows=160,
            validation_tokens=len(val_ds)*ctx, steps_per_epoch=len(train_loader),
            evaluation='epoch-end, model.eval(), full validation; fixed first 160 train windows',
            source_checkpoint=str(source), learning_rate=3e-4, weight_decay=.1, seed=42,
            note='Optimizer restored. Original shuffle/RNG state was not saved; resume uses seed 42.')
history=[]
status = dict(status='running', **meta, completed_epochs=completed)
write_json(status_path, status)
print(json.dumps(meta, ensure_ascii=False), flush=True)

@torch.no_grad()
def evaluate(loader):
    total, n = 0., 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0,1), y.flatten(), reduction='sum')
        total += loss.item()
        n += y.numel()
    return total/n

@torch.no_grad()
def observe(epoch):
    model.eval()
    record = dict(epoch=epoch, optimizer_steps=epoch*len(train_loader), train_loss=evaluate(train_eval), val_loss=evaluate(val_loader))
    record['perplexity'] = math.exp(record['val_loss'])
    record['elapsed_seconds'] = time.perf_counter()-started
    record['samples'] = []
    for text in ['이 영화는 정말', '기대하고 봤다가', '너무 지루하고']:
        ids=torch.tensor([tok.encode(text)], device=device)
        output=generate(model, ids, 40, ctx, temperature=0.0)
        record['samples'].append(dict(prompt=text, generated=tok.decode(output[0].tolist())))
    history.append(record)
    write_json(args.out/'metrics.json', dict(meta=meta, history=history))
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record

def save_checkpoint(path, epoch):
    temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                    completed_epochs=epoch, config=BASIC_CONFIG, metrics=history,
                    torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                    provenance=meta), temp)
    temp.replace(path)

try:
    initial=observe(completed)
    best_loss=initial['val_loss']
    save_checkpoint(args.out/'basic_best_ckpt.pth', completed)
    for epoch in range(completed+1, args.target+1):
        model.train()
        epoch_started=time.perf_counter()
        for batch_index,(x,y) in enumerate(train_loader):
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x).flatten(0,1), y.flatten())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at epoch {epoch}, batch {batch_index}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if (batch_index+1)%100==0:
                print(f'progress epoch={epoch}/{args.target} batch={batch_index+1}/{len(train_loader)} elapsed={time.perf_counter()-epoch_started:.1f}s',flush=True)
        record=observe(epoch)
        save_checkpoint(args.out/'basic_latest_ckpt.pth', epoch)
        if record['val_loss']<best_loss:
            best_loss=record['val_loss']
            save_checkpoint(args.out/'basic_best_ckpt.pth', epoch)
        status.update(completed_epochs=epoch, last_metrics=record, elapsed_seconds=time.perf_counter()-started)
        write_json(status_path,status)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history], 'o-',label='Train: fixed 160 windows',color='#2563EB')
    ax.plot([r['epoch'] for r in history],[r['val_loss'] for r in history], 'o-',label='Validation: all 557 windows',color='#D97706')
    ax.set(xlabel='Total completed epochs',ylabel='Cross entropy (nats/token)', title='Basic GPT — continuation to 10 epochs')
    ax.legend();ax.grid(alpha=.15);fig.tight_layout();fig.savefig(args.out/'loss_basic_10epochs.png',dpi=160)
    latest=torch.load(args.out/'basic_latest_ckpt.pth',map_location='cpu',weights_only=True)
    assert latest['completed_epochs']==args.target
    status.update(status='complete', completed_epochs=args.target, best_epoch=min(history,key=lambda r:r['val_loss'])['epoch'],elapsed_seconds=time.perf_counter()-started)
    write_json(status_path,status)
    print('COMPLETE '+json.dumps(status,ensure_ascii=False),flush=True)
except BaseException as error:
    status.update(status='failed', error=repr(error), elapsed_seconds=time.perf_counter()-started)
    write_json(status_path,status)
    raise
