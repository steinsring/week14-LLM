# -*- coding: utf-8 -*-
"""Export real forward-pass activations & weights from trained Mini GPT checkpoints
into JSON and a standalone 2D bbycroft.net/llm-style interactive HTML visualizer.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from model import GPTModel  # noqa: E402


MODELS = [
    {
        "id": "expanded_basic",
        "name": "Expanded Basic (6L · 8H · 256d)",
        "short_name": "Expanded Basic",
        "ckpt_path": "data/basic_expanded_10epochs/basic_best_ckpt.pth",
        "vocab_path": "data/basic_expanded_10epochs/vocab.json",
    },
    {
        "id": "basic",
        "name": "Basic (4L · 6H · 192d)",
        "short_name": "Basic",
        "ckpt_path": "data/basic_10epochs/basic_best_ckpt.pth",
        "vocab_path": "data/nsmc_bpe_vocab_basic.json",
    },
]

DEFAULT_PROMPTS = [
    "이 영화는 정말",
    "기대하고 봤다가",
    "너무 지루하고",
]


def token_label(tok: BPETokenizer, token_id: int) -> str:
    b = tok.id_to_token.get(token_id, b"")
    try:
        s = b.decode("utf-8")
        return s.replace(" ", "·").replace("\n", "↵")
    except UnicodeDecodeError:
        return f"0x{b.hex()}"


def tensor_stats(t: torch.Tensor) -> dict:
    flat = t.detach().float().reshape(-1)
    return {
        "min": round(float(flat.min().item()), 4),
        "max": round(float(flat.max().item()), 4),
        "mean": round(float(flat.mean().item()), 4),
        "std": round(float(flat.std(unbiased=False).item()), 4),
        "l2": round(float(torch.linalg.vector_norm(flat).item()), 4),
    }


def rlist(t: torch.Tensor, decimals: int = 3):
    arr = t.detach().cpu().float().tolist()

    def _round(v):
        if isinstance(v, list):
            return [_round(x) for x in v]
        return round(float(v), decimals)

    return _round(arr)


def param_breakdown(model: GPTModel) -> dict:
    tok_emb = sum(p.numel() for p in model.tok_emb.parameters())
    pos_emb = sum(p.numel() for p in model.pos_emb.parameters())
    att_qkv = 0
    att_out_proj = 0
    ffn = 0
    layernorms = sum(p.numel() for p in model.final_norm.parameters())
    for blk in model.trf_blocks:
        att_qkv += (
            sum(p.numel() for p in blk.att.W_query.parameters())
            + sum(p.numel() for p in blk.att.W_key.parameters())
            + sum(p.numel() for p in blk.att.W_value.parameters())
        )
        att_out_proj += sum(p.numel() for p in blk.att.out_proj.parameters())
        ffn += sum(p.numel() for p in blk.ff.parameters())
        layernorms += sum(p.numel() for p in blk.norm1.parameters()) + sum(
            p.numel() for p in blk.norm2.parameters()
        )
    out_head = sum(p.numel() for p in model.out_head.parameters())
    total = sum(p.numel() for p in model.parameters())
    assert (
        tok_emb + pos_emb + att_qkv + att_out_proj + ffn + layernorms + out_head
        == total
    )
    return {
        "tok_emb": tok_emb,
        "pos_emb": pos_emb,
        "att_qkv": att_qkv,
        "att_out_proj": att_out_proj,
        "ffn": ffn,
        "layernorms": layernorms,
        "out_head": out_head,
        "total": total,
    }


@torch.no_grad()
def trace_prompt(model: GPTModel, tok: BPETokenizer, cfg: dict, prompt: str) -> dict:
    ids = tok.encode(prompt)
    if len(ids) > 10:
        ids = ids[:10]
    if len(ids) == 0:
        ids = [tok.get_bos_id()]

    idx = torch.tensor([ids], dtype=torch.long)
    seq_len = len(ids)
    n_heads = cfg["n_heads"]
    emb_dim = cfg["emb_dim"]
    head_dim = emb_dim // n_heads

    tokens_info = []
    for pos, tid in enumerate(ids):
        b = tok.id_to_token.get(tid, b"")
        tokens_info.append(
            {
                "pos": pos,
                "id": int(tid),
                "label": token_label(tok, tid),
                "hex": b.hex(),
            }
        )

    # Embeddings
    tok_emb = model.tok_emb(idx)[0]  # (T, C)
    pos_emb = model.pos_emb(torch.arange(seq_len, device=idx.device))  # (T, C)
    x0 = tok_emb + pos_emb  # (T, C)
    x = model.drop_emb(x0)  # eval mode -> identity

    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=idx.device), diagonal=1
    )

    layers_trace = []
    for layer_idx, block in enumerate(model.trf_blocks):
        x_in = x
        in_norms = [round(float(torch.linalg.vector_norm(x_in[t]).item()), 4) for t in range(seq_len)]

        # LayerNorm 1
        ln1_mean = x_in.mean(dim=-1, keepdim=False)
        ln1_var = x_in.var(dim=-1, keepdim=False, unbiased=False)
        ln1_std = torch.sqrt(ln1_var + block.norm1.eps)
        ln1_out = block.norm1(x_in)  # (T, C)

        # Multi-Head Causal Self-Attention
        q_all = block.att.W_query(ln1_out)  # (T, C)
        k_all = block.att.W_key(ln1_out)  # (T, C)
        v_all = block.att.W_value(ln1_out)  # (T, C)

        q_h = q_all.view(seq_len, n_heads, head_dim).transpose(0, 1)  # (H, T, D)
        k_h = k_all.view(seq_len, n_heads, head_dim).transpose(0, 1)  # (H, T, D)
        v_h = v_all.view(seq_len, n_heads, head_dim).transpose(0, 1)  # (H, T, D)

        raw_scores = (q_h @ k_h.transpose(-2, -1)) / math.sqrt(head_dim)  # (H, T, T)
        masked_scores = raw_scores.masked_fill(causal_mask.unsqueeze(0), -torch.inf)
        attn_weights = torch.softmax(masked_scores, dim=-1)  # (H, T, T)
        head_out = attn_weights @ v_h  # (H, T, D)

        concat = head_out.transpose(0, 1).contiguous().view(seq_len, emb_dim)  # (T, C)
        mha_out = block.att.out_proj(concat)  # (T, C)
        res1 = x_in + block.drop_shortcut(mha_out)
        res1_norms = [round(float(torch.linalg.vector_norm(res1[t]).item()), 4) for t in range(seq_len)]

        # LayerNorm 2
        ln2_mean = res1.mean(dim=-1, keepdim=False)
        ln2_var = res1.var(dim=-1, keepdim=False, unbiased=False)
        ln2_std = torch.sqrt(ln2_var + block.norm2.eps)
        ln2_out = block.norm2(res1)  # (T, C)

        # FeedForward
        ff_fc1 = block.ff.layers[0](ln2_out)  # (T, 4*C)
        ff_gelu = block.ff.layers[1](ff_fc1)  # (T, 4*C)
        ff_out = block.ff.layers[2](ff_gelu)  # (T, C)
        res2 = res1 + block.drop_shortcut(ff_out)
        out_norms = [round(float(torch.linalg.vector_norm(res2[t]).item()), 4) for t in range(seq_len)]

        fc1_stats = tensor_stats(ff_fc1)
        fc1_stats["active_gt0_ratio"] = round(float((ff_fc1 > 0).float().mean().item()), 4)
        gelu_stats = tensor_stats(ff_gelu)

        layers_trace.append(
            {
                "layer_idx": layer_idx,
                "ln1": {
                    "mean": rlist(ln1_mean, 4),
                    "std": rlist(ln1_std, 4),
                    "out": rlist(ln1_out, 3),
                    "stats": tensor_stats(ln1_out),
                },
                "att": {
                    "q": rlist(q_h, 3),
                    "k": rlist(k_h, 3),
                    "v": rlist(v_h, 3),
                    "scores": rlist(raw_scores, 3),
                    "weights": rlist(attn_weights, 4),
                    "head_out": rlist(head_out, 3),
                    "out": rlist(mha_out, 3),
                    "q_stats": tensor_stats(q_h),
                    "k_stats": tensor_stats(k_h),
                    "v_stats": tensor_stats(v_h),
                    "scores_stats": tensor_stats(raw_scores),
                    "out_stats": tensor_stats(mha_out),
                },
                "res1": {
                    "out": rlist(res1, 3),
                    "stats": tensor_stats(res1),
                },
                "ln2": {
                    "mean": rlist(ln2_mean, 4),
                    "std": rlist(ln2_std, 4),
                    "out": rlist(ln2_out, 3),
                    "stats": tensor_stats(ln2_out),
                },
                "ff": {
                    "fc1_slice": rlist(ff_fc1[:, :64], 3),
                    "fc1_full_dim": int(ff_fc1.shape[-1]),
                    "fc1_stats": fc1_stats,
                    "gelu_stats": gelu_stats,
                    "out": rlist(ff_out, 3),
                    "out_stats": tensor_stats(ff_out),
                },
                "res2": {
                    "out": rlist(res2, 3),
                    "stats": tensor_stats(res2),
                },
                "layer_summary": {
                    "in_norm": in_norms,
                    "res1_norm": res1_norms,
                    "out_norm": out_norms,
                },
            }
        )
        x = res2

    # Final Norm & LM Head
    final_mean = x.mean(dim=-1, keepdim=False)
    final_var = x.var(dim=-1, keepdim=False, unbiased=False)
    final_std = torch.sqrt(final_var + model.final_norm.eps)
    final_norm_out = model.final_norm(x)  # (T, C)
    logits = model.out_head(final_norm_out)  # (T, V)

    # Exact forward verification against model(idx)
    ref_logits = model(idx)[0]
    max_abs_err = float((logits - ref_logits).abs().max().item())
    assert max_abs_err < 1e-5, f"Verification failed! max_abs_err={max_abs_err}"

    # Per-position top candidates & entropy
    probs = torch.softmax(logits, dim=-1)  # (T, V)
    positions_pred = []
    for t in range(seq_len):
        k_top = 25 if t == seq_len - 1 else 12
        top_vals, top_ids = torch.topk(logits[t], k=k_top)
        top_probs = probs[t, top_ids]
        p_t = probs[t].clamp_min(1e-12)
        entropy = float(-(p_t * torch.log(p_t)).sum().item())
        cands = []
        for rank in range(k_top):
            cid = int(top_ids[rank].item())
            cands.append(
                {
                    "id": cid,
                    "label": token_label(tok, cid),
                    "logit": round(float(top_vals[rank].item()), 4),
                    "prob": round(float(top_probs[rank].item()), 5),
                }
            )
        positions_pred.append(
            {
                "pos": t,
                "entropy": round(entropy, 4),
                "top": cands,
            }
        )

    # Greedy 8-token continuation preview
    gen_ids = idx.clone()
    gen_steps = []
    ctx_len = cfg["context_length"]
    for _ in range(8):
        cond = gen_ids[:, -ctx_len:]
        step_logits = model(cond)[:, -1, :]
        step_probs = torch.softmax(step_logits, dim=-1)
        next_id = int(torch.argmax(step_probs, dim=-1).item())
        next_prob = float(step_probs[0, next_id].item())
        gen_steps.append(
            {
                "id": next_id,
                "label": token_label(tok, next_id),
                "prob": round(next_prob, 4),
            }
        )
        gen_ids = torch.cat([gen_ids, torch.tensor([[next_id]], dtype=torch.long)], dim=1)

    continuation_text = tok.decode(gen_ids[0].tolist())

    return {
        "prompt": prompt,
        "seq_len": seq_len,
        "max_abs_err": max_abs_err,
        "tokens": tokens_info,
        "embeddings": {
            "tok_emb": rlist(tok_emb, 3),
            "pos_emb": rlist(pos_emb, 3),
            "x0": rlist(x0, 3),
            "tok_stats": tensor_stats(tok_emb),
            "pos_stats": tensor_stats(pos_emb),
            "x0_stats": tensor_stats(x0),
        },
        "layers": layers_trace,
        "final_norm": {
            "mean": rlist(final_mean, 4),
            "std": rlist(final_std, 4),
            "out": rlist(final_norm_out, 3),
            "stats": tensor_stats(final_norm_out),
        },
        "output": {
            "logits_stats": tensor_stats(logits),
            "positions": positions_pred,
            "greedy_steps": gen_steps,
            "greedy_text": continuation_text,
        },
    }


def export_all(prompts: list[str], out_json: Path, out_html: Path, template_path: Path):
    models_data = []
    for spec in MODELS:
        ckpt_file = REPO_ROOT / spec["ckpt_path"]
        vocab_file = REPO_ROOT / spec["vocab_path"]
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]

        tok = BPETokenizer().load(vocab_file)
        assert len(tok.id_to_token) == cfg["vocab_size"], (
            f"Vocab mismatch for {spec['id']}: {len(tok.id_to_token)} != {cfg['vocab_size']}"
        )

        model = GPTModel(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        params = param_breakdown(model)
        metrics_list = ckpt.get("metrics") or []
        best_metric = None
        if metrics_list:
            best_metric = min(metrics_list, key=lambda m: m.get("val_loss", float("inf")))

        prompt_traces = []
        for p in prompts:
            tr = trace_prompt(model, tok, cfg, p)
            print(
                f"[{spec['id']}] prompt={p!r} T={tr['seq_len']} max_abs_err={tr['max_abs_err']:.2e} "
                f"top1={tr['output']['positions'][-1]['top'][0]['label']!r}"
            )
            prompt_traces.append(tr)

        models_data.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "short_name": spec["short_name"],
                "ckpt_path": spec["ckpt_path"],
                "vocab_path": spec["vocab_path"],
                "completed_epochs": ckpt.get("completed_epochs"),
                "best_val_loss": round(float(best_metric["val_loss"]), 4) if best_metric else None,
                "best_perplexity": round(float(best_metric["perplexity"]), 2) if best_metric else None,
                "config": cfg,
                "params": params,
                "prompts": prompt_traces,
            }
        )

    payload = {
        "meta": {
            "title": "Mini GPT 2D LLM Visualizer",
            "subtitle": "실제 학습된 Mini GPT 체크포인트의 순전파 텐서·어텐션·잔차 흐름 (bbycroft.net/llm 스타일 2D)",
            "prompts": prompts,
        },
        "models": models_data,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    out_json.write_text(json_str, encoding="utf-8")
    print(f"Wrote JSON: {out_json} ({len(json_str) / 1024:.1f} KB)")

    if template_path.exists():
        tpl = template_path.read_text(encoding="utf-8")
        safe_json = json_str.replace("</", "<\\/")
        if "__TRACE_DATA_JSON__" not in tpl:
            raise ValueError("Template missing __TRACE_DATA_JSON__ placeholder")
        html_str = tpl.replace("__TRACE_DATA_JSON__", safe_json, 1)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(html_str, encoding="utf-8")
        print(f"Wrote HTML: {out_html} ({len(html_str) / (1024 * 1024):.2f} MB)")
    else:
        print(f"Template not found yet at {template_path}; skipped HTML build.")


def main():
    parser = argparse.ArgumentParser(description="Export Mini GPT 2D LLM Visualizer trace data and HTML.")
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/report-assets/llm-viz-2d/trace_data.json")
    parser.add_argument("--out-html", type=Path, default=REPO_ROOT / "demo/llm_viz_2d.html")
    parser.add_argument("--template", type=Path, default=REPO_ROOT / "tools/llm_viz_2d_template.html")
    args = parser.parse_args()
    export_all(args.prompts, args.out_json, args.out_html, args.template)


if __name__ == "__main__":
    main()
