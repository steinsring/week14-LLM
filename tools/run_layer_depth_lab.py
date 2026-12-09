# -*- coding: utf-8 -*-
"""Controlled Transformer Block depth (n_layers) & iso-parameter depth-vs-width
experiments on RTX 5070 using the Expanded Basic NSMC dataset.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from model import GPTModel, generate_text_simple  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

EXPERIMENTS = [
    # Experiment A: Depth Sweep (emb_dim=256, n_heads=8 fixed)
    {"key": "L1_d256",  "label": "1층 · 256d",  "group": "depth", "n_layers": 1,  "emb_dim": 256, "n_heads": 8},
    {"key": "L2_d256",  "label": "2층 · 256d",  "group": "depth", "n_layers": 2,  "emb_dim": 256, "n_heads": 8},
    {"key": "L4_d256",  "label": "4층 · 256d",  "group": "depth", "n_layers": 4,  "emb_dim": 256, "n_heads": 8},
    {"key": "L6_d256",  "label": "6층 · 256d",  "group": "both",  "n_layers": 6,  "emb_dim": 256, "n_heads": 8},
    {"key": "L10_d256", "label": "10층 · 256d", "group": "depth", "n_layers": 10, "emb_dim": 256, "n_heads": 8},
    # Experiment B: Iso-parameter Depth vs Width (~7.3M)
    {"key": "L2_d384",  "label": "2층 · 384d (넓게)",  "group": "isoparam", "n_layers": 2,  "emb_dim": 384, "n_heads": 8},
    {"key": "L12_d192", "label": "12층 · 192d (깊게)", "group": "isoparam", "n_layers": 12, "emb_dim": 192, "n_heads": 6},
]


def load_ds(path: Path, ctx: int) -> TensorDataset:
    payload = torch.load(path, weights_only=True, map_location="cpu")
    ids = payload["token_ids"]
    windows = ids.unfold(0, ctx + 1, ctx)
    return TensorDataset(windows[:, :-1].contiguous(), windows[:, 1:].contiguous())


@torch.no_grad()
def eval_loss(model: GPTModel, loader: DataLoader, device: torch.device) -> float:
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = torch.nn.functional.cross_entropy(
            model(x).flatten(0, 1), y.flatten(), reduction="sum"
        )
        total += float(loss.item())
        n += y.numel()
    return total / n


def run_one(spec: dict, train_ds, train_eval_loader, val_loader, tok: BPETokenizer, epochs: int, device: torch.device) -> dict:
    ctx = 128
    cfg = {
        "vocab_size": 5000,
        "context_length": ctx,
        "emb_dim": spec["emb_dim"],
        "n_heads": spec["n_heads"],
        "n_layers": spec["n_layers"],
        "drop_rate": 0.1,
        "qkv_bias": False,
    }
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    model = GPTModel(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    history = []
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    peak_vram_overall = 0.0

    # Epoch 0 (before training)
    model.eval()
    tr0 = eval_loss(model, train_eval_loader, device)
    va0 = eval_loss(model, val_loader, device)
    history.append(
        {
            "epoch": 0,
            "train_loss": round(tr0, 4),
            "val_loss": round(va0, 4),
            "perplexity": round(math.exp(va0), 2),
            "epoch_sec": 0.0,
            "peak_vram_mb": 0.0,
        }
    )

    for epoch in range(1, epochs + 1):
        gen = torch.Generator().manual_seed(2000 + epoch)
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True, generator=gen)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
            ep_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            ep_vram = 0.0
        ep_sec = time.perf_counter() - t0
        peak_vram_overall = max(peak_vram_overall, ep_vram)

        model.eval()
        tr_l = eval_loss(model, train_eval_loader, device)
        va_l = eval_loss(model, val_loader, device)
        if va_l < best_val:
            best_val = va_l
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_l, 4),
                "val_loss": round(va_l, 4),
                "perplexity": round(math.exp(va_l), 2),
                "epoch_sec": round(ep_sec, 2),
                "peak_vram_mb": round(ep_vram, 1),
            }
        )
        print(
            f"[{spec['key']}] ep={epoch}/{epochs} tr={tr_l:.4f} val={va_l:.4f} "
            f"sec={ep_sec:.2f}s vram={ep_vram:.1f}MB",
            flush=True,
        )

    # Greedy sample from best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    prompt = "이 영화는 정말"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out_ids = generate_text_simple(model, idx, max_new_tokens=24, context_size=ctx)
    sample_text = tok.decode(out_ids[0].tolist())

    avg_ep_sec = sum(r["epoch_sec"] for r in history[1:]) / max(1, len(history) - 1)
    last_r = history[-1]
    overfit_gap = round(last_r["val_loss"] - last_r["train_loss"], 4)

    del model, optimizer, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "key": spec["key"],
        "label": spec["label"],
        "group": spec["group"],
        "config": cfg,
        "total_params": total_params,
        "best_val_loss": round(best_val, 4),
        "best_perplexity": round(math.exp(best_val), 2),
        "best_epoch": best_epoch,
        "final_overfit_gap": overfit_gap,
        "avg_epoch_sec": round(avg_ep_sec, 2),
        "peak_vram_mb": round(peak_vram_overall, 1),
        "sample_prompt": prompt,
        "sample_text": sample_text,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/report-assets/layer-depth-lab/results.json")
    parser.add_argument("--out-html", type=Path, default=REPO_ROOT / "demo/layer_depth_lab.html")
    parser.add_argument("--template", type=Path, default=REPO_ROOT / "tools/layer_depth_lab_template.html")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = REPO_ROOT / "data/basic_expanded_10epochs"
    tok = BPETokenizer().load(data_dir / "vocab.json")
    train_ds = load_ds(data_dir / "train.pt", 128)
    val_ds = load_ds(data_dir / "val.pt", 128)
    train_eval_loader = DataLoader(torch.utils.data.Subset(train_ds, range(160)), batch_size=16)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    t_start = time.perf_counter()
    runs = []
    for spec in EXPERIMENTS:
        runs.append(run_one(spec, train_ds, train_eval_loader, val_loader, tok, args.epochs, device))

    payload = {
        "meta": {
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "torch_version": str(torch.__version__),
            "epochs": args.epochs,
            "train_windows": len(train_ds),
            "val_windows": len(val_ds),
            "vocab_size": 5000,
            "context_length": 128,
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        },
        "runs": runs,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    args.out_json.write_text(json_str, encoding="utf-8")
    print(f"Wrote JSON: {args.out_json} ({len(json_str) / 1024:.1f} KB)", flush=True)

    if args.template.exists():
        tpl = args.template.read_text(encoding="utf-8")
        if "__RESULTS_JSON__" not in tpl:
            raise ValueError("Template missing __RESULTS_JSON__")
        html_str = tpl.replace("__RESULTS_JSON__", json_str.replace("</", "<\\/"), 1)
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(html_str, encoding="utf-8")
        print(f"Wrote HTML: {args.out_html} ({len(html_str) / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
