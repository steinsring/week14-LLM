# -*- coding: utf-8 -*-
"""Controlled LayerNorm ON vs OFF experiment on RTX 5070 recording loss,
pre-clip gradient norms (total & per-layer), and activation L2 norms.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from model import GPTModel  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")


def load_ds(path: Path, ctx: int) -> TensorDataset:
    payload = torch.load(path, weights_only=True, map_location="cpu")
    ids = payload["token_ids"]
    windows = ids.unfold(0, ctx + 1, ctx)
    return TensorDataset(windows[:, :-1].contiguous(), windows[:, 1:].contiguous())


def remove_layernorms(model: GPTModel) -> GPTModel:
    for blk in model.trf_blocks:
        blk.norm1 = nn.Identity()
        blk.norm2 = nn.Identity()
    model.final_norm = nn.Identity()
    return model


def disable_residuals(model: GPTModel) -> GPTModel:
    def _no_res_forward(self, x):
        x = self.drop_shortcut(self.att(self.norm1(x)))
        x = self.drop_shortcut(self.ff(self.norm2(x)))
        return x

    for blk in model.trf_blocks:
        blk.forward = types.MethodType(_no_res_forward, blk)
    return model


def grad_norm_of(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


@torch.no_grad()
def eval_metrics(model: GPTModel, tr_loader, va_loader, sample_x: torch.Tensor, device: torch.device):
    model.eval()

    def _loss(loader):
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            l = torch.nn.functional.cross_entropy(
                model(x).flatten(0, 1), y.flatten(), reduction="sum"
            )
            tot += float(l.item())
            n += y.numel()
        return tot / n

    tr_l = _loss(tr_loader)
    va_l = _loss(va_loader)

    # Per-layer activation L2 norm (mean across batch*seq tokens)
    sx = sample_x.to(device)
    B, T = sx.shape
    h = model.tok_emb(sx) + model.pos_emb(torch.arange(T, device=device))
    h = model.drop_emb(h)
    act_norms = [round(float(torch.linalg.vector_norm(h.float(), dim=-1).mean().item()), 3)]
    for blk in model.trf_blocks:
        h = blk(h)
        act_norms.append(round(float(torch.linalg.vector_norm(h.float(), dim=-1).mean().item()), 3))

    model.train()
    return tr_l, va_l, act_norms


def run_variant(
    key: str,
    label: str,
    use_ln: bool,
    use_res: bool,
    init_state: dict,
    cfg: dict,
    train_ds: TensorDataset,
    tr_eval: DataLoader,
    va_eval: DataLoader,
    sample_x: torch.Tensor,
    epochs: int,
    device: torch.device,
) -> dict:
    model = GPTModel(cfg)
    model.load_state_dict(copy.deepcopy(init_state))
    if not use_ln:
        remove_layernorms(model)
    if not use_res:
        disable_residuals(model)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    steps_per_epoch = len(train_ds) // 16
    total_steps = steps_per_epoch * epochs

    sample_steps = {1, 5, 10, 25}
    for s in range(50, total_steps + 1, 50):
        sample_steps.add(s)
    for ep in range(1, epochs + 1):
        sample_steps.add(ep * steps_per_epoch)

    records = []
    diverged_step = None
    step = 0
    t0 = time.perf_counter()

    # Step 0 initial eval
    tr0, va0, act0 = eval_metrics(model, tr_eval, va_eval, sample_x, device)
    records.append(
        {
            "step": 0,
            "epoch": 0,
            "train_loss": round(tr0, 4),
            "val_loss": round(va0, 4),
            "total_grad_norm": 0.0,
            "layer_grad_norms": [0.0] * (cfg["n_layers"] + 2),
            "act_norms": act0,
        }
    )

    for epoch in range(1, epochs + 1):
        gen = torch.Generator().manual_seed(2000 + epoch)
        loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True, generator=gen)
        model.train()
        for x, y in loader:
            step += 1
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
            if not torch.isfinite(loss):
                diverged_step = step
                print(f"[{key}] DIVERGED at step {step}", flush=True)
                break
            loss.backward()

            if step in sample_steps:
                tot_gn = grad_norm_of(model.parameters())
                mod_gns = [round(grad_norm_of(model.tok_emb.parameters()), 4)]
                for blk in model.trf_blocks:
                    mod_gns.append(round(grad_norm_of(blk.parameters()), 4))
                mod_gns.append(round(grad_norm_of(model.out_head.parameters()), 4))

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                tr_l, va_l, acts = eval_metrics(model, tr_eval, va_eval, sample_x, device)
                if not (math.isfinite(tr_l) and math.isfinite(va_l) and math.isfinite(tot_gn)):
                    diverged_step = step
                    print(f"[{key}] DIVERGED (eval) at step {step}", flush=True)
                    break
                records.append(
                    {
                        "step": step,
                        "epoch": round(step / steps_per_epoch, 2),
                        "train_loss": round(tr_l, 4),
                        "val_loss": round(va_l, 4),
                        "total_grad_norm": round(tot_gn, 4),
                        "layer_grad_norms": mod_gns,
                        "act_norms": acts,
                    }
                )
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        if diverged_step is not None:
            break
        last = records[-1]
        print(
            f"[{key}] ep={epoch}/{epochs} step={step} tr={last['train_loss']:.4f} "
            f"val={last['val_loss']:.4f} gnorm={last['total_grad_norm']:.3f} acts={last['act_norms'][0]}->{last['act_norms'][-1]}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "key": key,
        "label": label,
        "use_ln": use_ln,
        "use_res": use_res,
        "diverged_step": diverged_step,
        "elapsed_seconds": elapsed,
        "best_val_loss": min(r["val_loss"] for r in records),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/report-assets/layernorm-lab/results.json")
    parser.add_argument("--out-html", type=Path, default=REPO_ROOT / "demo/layernorm_lab.html")
    parser.add_argument("--template", type=Path, default=REPO_ROOT / "tools/layernorm_lab_template.html")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = {
        "vocab_size": 5000,
        "context_length": 128,
        "emb_dim": 256,
        "n_heads": 8,
        "n_layers": 6,
        "drop_rate": 0.1,
        "qkv_bias": False,
    }

    data_dir = REPO_ROOT / "data/basic_expanded_10epochs"
    train_ds = load_ds(data_dir / "train.pt", 128)
    val_ds = load_ds(data_dir / "val.pt", 128)
    tr_eval = DataLoader(torch.utils.data.Subset(train_ds, range(64)), batch_size=16)
    va_eval = DataLoader(torch.utils.data.Subset(val_ds, range(64)), batch_size=16)
    sample_x = torch.stack([val_ds[i][0] for i in range(8)])

    torch.manual_seed(42)
    init_state = GPTModel(cfg).state_dict()

    cached = {}
    if not args.force and args.out_json.exists():
        old = json.loads(args.out_json.read_text(encoding="utf-8"))
        for r in old.get("runs", []):
            cached[r["key"]] = r

    ln_on = cached.get("ln_on") or run_variant(
        "ln_on", "정상 (LN + Res)", True, True, init_state, cfg, train_ds, tr_eval, va_eval, sample_x, args.epochs, device
    )
    ln_on["label"] = "정상 (LN + Res)"
    ln_off = cached.get("ln_off") or run_variant(
        "ln_off", "LN OFF", False, True, init_state, cfg, train_ds, tr_eval, va_eval, sample_x, args.epochs, device
    )
    ln_off["label"] = "LN OFF"
    res_off = cached.get("res_off") or run_variant(
        "res_off", "Residual OFF", True, False, init_state, cfg, train_ds, tr_eval, va_eval, sample_x, args.epochs, device
    )

    payload = {
        "meta": {
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "config": cfg,
            "epochs": args.epochs,
            "steps_per_epoch": len(train_ds) // 16,
            "grad_modules": ["tok_emb", "B0", "B1", "B2", "B3", "B4", "B5", "out_head"],
            "act_stages": ["x0", "B0", "B1", "B2", "B3", "B4", "B5"],
        },
        "runs": [ln_on, ln_off, res_off],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    args.out_json.write_text(json_str, encoding="utf-8")
    print(f"Wrote JSON: {args.out_json} ({len(json_str) / 1024:.1f} KB)", flush=True)

    tpl = args.template.read_text(encoding="utf-8")
    if "__LN_DATA_JSON__" not in tpl:
        raise ValueError("Template missing __LN_DATA_JSON__")
    html_str = tpl.replace("__LN_DATA_JSON__", json_str.replace("</", "<\\/"), 1)
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html_str, encoding="utf-8")
    print(f"Wrote HTML: {args.out_html} ({len(html_str) / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
