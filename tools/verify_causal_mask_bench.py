"""Reproducible CUDA mask benchmark; run with --repo PATH --out PATH.

Full attention uses the project's exact eager attention function (dropout off),
or PyTorch SDPA. No model training, weights, or project source are modified.
"""
import argparse, gc, json, random, statistics, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--repo', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
sys.path.insert(0, str(Path(args.repo) / 'src'))
from attention_practice import scaled_dot_product_attention as eager

torch.manual_seed(20261209)
random.seed(20261209)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device = 'cuda'
methods = ['cached_bool', 'project_float_to_bool', 'new_bool', 'sdpa']
result = {'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(), 'batch': 4, 'heads': 8, 'head_dim': 32,
    'dropout': 0, 'tf32': False, 'timing': 'synchronized wall and CUDA events',
    'memory_unit': 'MiB', 'full_repeats': 5, 'full_iterations_per_repeat': '100 for T<=512, 10 otherwise',
    'mask_repeats': 3, 'mask_calls_per_repeat': 10000,
    'note': 'QKV supplied, no projections/optimizer; Fwd+Bwd; capacity=T for full attention; method order randomized per shape'},
    'mask_only': [], 'attention': [], 'correctness': []}
outpath = Path(args.out)
def save():
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(result, indent=2), encoding='utf-8')

def clean():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

def cached_buffers(method, capacity):
    if method == 'cached_bool':
        return torch.ones(capacity, capacity, device=device, dtype=torch.bool).triu_(1)
    if method == 'project_float_to_bool':
        return torch.ones(capacity, capacity, device=device).triu_(1)
    return None

def mask_for(method, buf, T):
    if method == 'cached_bool':
        return buf[:T, :T]
    if method == 'project_float_to_bool':
        return buf.bool()[:T, :T]
    return torch.ones(T, T, device=device, dtype=torch.bool).triu_(1)

def timed(fn, count):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    start.record()
    for _ in range(count):
        fn()
    end.record()
    end.synchronize()
    return (time.perf_counter()-begin)*1000/count, start.elapsed_time(end)/count

for T in (128, 2048):
    for method in methods[:-1]:
        clean()
        # Fixed capacity exposes conversion-before-slicing in current project.
        buf = cached_buffers(method, 2048)
        def step():
            m = mask_for(method, buf, T)
        for _ in range(100): step()
        rows = [timed(step, 10000) for _ in range(3)]
        row = {'T': T, 'capacity': 2048, 'method': method,
               'wall_ms_per_call': [x[0] for x in rows],
               'cuda_ms_per_call': [x[1] for x in rows]}
        result['mask_only'].append(row)
        print('MASK', T, method, '10k wall seconds', round(statistics.median(x[0] for x in rows)*10, 3), flush=True)
        del buf
        save()

for dtype_name, dtype in [('fp32', torch.float32), ('bf16', torch.bfloat16)]:
    # Output and Q/K/V gradient agreement; dropout=0 for all methods.
    clean()
    T = 128
    q, k, v = [torch.randn(4, 8, T, 32, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
    mask = cached_buffers('cached_bool', T)
    upstream = torch.randn_like(q)
    ref, _ = eager(q, k, v, mask)
    ref_grad = torch.autograd.grad(ref, (q,k,v), upstream)
    fast = F.scaled_dot_product_attention(q,k,v,is_causal=True)
    fast_grad = torch.autograd.grad(fast, (q,k,v), upstream)
    # BF16 operation ordering can differ; FP32 is the strict correctness check.
    if dtype == torch.float32:
        torch.testing.assert_close(fast, ref, atol=3e-5, rtol=3e-4)
        for a,b in zip(fast_grad, ref_grad): torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-4)
    result['correctness'].append({'dtype':dtype_name,
        'max_output_abs_error': (fast-ref).abs().max().item(),
        'max_gradient_abs_error': max((a-b).abs().max().item() for a,b in zip(fast_grad,ref_grad))})
    del q,k,v,mask,upstream,ref,ref_grad,fast,fast_grad,_
    for T in (128,256,512,1024,2048):
        order = methods.copy()
        random.shuffle(order)
        for method in order:
            clean()
            baseline = torch.cuda.memory_allocated()
            # Same input values for every method at each shape.
            torch.manual_seed(1000+T)
            q,k,v = [torch.randn(4,8,T,32,device=device,dtype=dtype,requires_grad=True) for _ in range(3)]
            upstream = torch.randn_like(q)
            buf = cached_buffers(method,T)
            torch.cuda.synchronize()
            idle_before = torch.cuda.memory_allocated()
            def step():
                if method == 'sdpa':
                    y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
                else:
                    m = mask_for(method,buf,T)
                    y,_ = eager(q,k,v,m)
                y.backward(upstream)
                q.grad=k.grad=v.grad=None
            for _ in range(10): step()
            torch.cuda.synchronize()
            timings = [timed(step,100 if T <= 512 else 10) for _ in range(5)]
            # Isolate single warmed forward+backward peak; retain buffer and QKV.
            clean()
            torch.cuda.reset_peak_memory_stats()
            step()
            torch.cuda.synchronize()
            row = {'dtype':dtype_name,'T':T,'method':method,
                'wall_ms': [x[0] for x in timings], 'cuda_ms':[x[1] for x in timings],
                'wall_ms_median':statistics.median(x[0] for x in timings),
                'cuda_ms_median':statistics.median(x[1] for x in timings),
                'persistent_mask_mib':0 if buf is None else buf.numel()*buf.element_size()/2**20,
                'idle_before_mib':(idle_before-baseline)/2**20,
                'idle_after_mib':(torch.cuda.memory_allocated()-baseline)/2**20,
                'peak_allocated_mib':(torch.cuda.max_memory_allocated()-baseline)/2**20,
                'reserved_after_mib':torch.cuda.memory_reserved()/2**20}
            result['attention'].append(row)
            print('FULL',dtype_name,T,method,'wall',round(row['wall_ms_median'],4),
                  'peak',round(row['peak_allocated_mib'],2),'idle',round(row['idle_after_mib'],2),flush=True)
            del q,k,v,upstream,buf
            save()
result['complete']=True
save()
print('COMPLETE',outpath,flush=True)
