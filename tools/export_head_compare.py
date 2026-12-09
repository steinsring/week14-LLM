# -*- coding: utf-8 -*-
"""Export real attention weights & specialization metrics from trained
Single-Head (H=1) vs Multi-Head (H=8) checkpoints into a visual HTML page.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from model import GPTModel, generate_text_simple  # noqa: E402

PROMPTS = [
    "배우 연기는 좋았는데 스토리가 너무 지루했다",
    "이 영화는 정말 기대하고 봤다가 실망했다",
    "감독 연출은 대단한데 결말이 아쉽다",
]


def token_label(tok: BPETokenizer, tid: int) -> str:
    b = tok.id_to_token.get(tid, b"")
    try:
        return b.decode("utf-8").replace(" ", "·").replace("\n", "↵")
    except UnicodeDecodeError:
        return f"0x{b.hex()}"


@torch.no_grad()
def extract_model_traces(ckpt_path: Path, tok: BPETokenizer) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = GPTModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())

    prompt_results = []
    for text in PROMPTS:
        ids = tok.encode(text)
        idx = torch.tensor([ids], dtype=torch.long)
        seq_len = len(ids)

        toks = [
            {"pos": i, "id": int(tid), "label": token_label(tok, int(tid))}
            for i, tid in enumerate(ids)
        ]

        x = model.tok_emb(idx) + model.pos_emb(torch.arange(seq_len))
        x = model.drop_emb(x)

        layers = []
        for l_idx, block in enumerate(model.trf_blocks):
            normed = block.norm1(x)
            att_out, weights = block.att(
                normed, causal_mask=True, return_attention_weights=True
            )
            x = x + block.drop_shortcut(att_out)
            x = x + block.drop_shortcut(block.ff(block.norm2(x)))

            w = weights[0]  # (H, T, T)
            H = w.shape[0]
            heads_meta = []
            for h in range(H):
                wh = w[h]  # (T, T)
                ent_list = []
                dist_list = []
                top_k_list = []
                top_w_list = []
                for q in range(seq_len):
                    row = wh[q, : q + 1]
                    p_safe = row.clamp_min(1e-12)
                    ent = float(-(p_safe * torch.log(p_safe)).sum().item())
                    dists = torch.arange(q, -1, -1, dtype=row.dtype)
                    mean_d = float((row * dists).sum().item())
                    tk = int(torch.argmax(row).item())
                    tw = float(row[tk].item())
                    ent_list.append(round(ent, 3))
                    dist_list.append(round(mean_d, 3))
                    top_k_list.append(tk)
                    top_w_list.append(round(tw, 3))
                heads_meta.append(
                    {
                        "head": h,
                        "weights": [[round(float(v), 4) for v in r] for r in wh.tolist()],
                        "entropy": ent_list,
                        "mean_dist": dist_list,
                        "top_key": top_k_list,
                        "top_weight": top_w_list,
                    }
                )
            layers.append({"layer": l_idx, "heads": heads_meta})

        # Greedy 30-token generation & bigram repetition analysis
        gen_out = generate_text_simple(model, idx, max_new_tokens=30, context_size=cfg["context_length"])
        gen_ids = gen_out[0].tolist()[seq_len:]
        bigram_counts = {}
        for i in range(len(gen_ids) - 1):
            bg = (gen_ids[i], gen_ids[i + 1])
            bigram_counts[bg] = bigram_counts.get(bg, 0) + 1
        repeat_mask = [False] * len(gen_ids)
        for i in range(len(gen_ids) - 1):
            if bigram_counts.get((gen_ids[i], gen_ids[i + 1]), 0) >= 2:
                repeat_mask[i] = True
                repeat_mask[i + 1] = True
        gen_tokens = [
            {"id": int(tid), "label": token_label(tok, int(tid)), "is_repeat": repeat_mask[i]}
            for i, tid in enumerate(gen_ids)
        ]
        unique_ratio = round(len(set(gen_ids)) / max(1, len(gen_ids)), 3)
        repeat_ratio = round(sum(repeat_mask) / max(1, len(gen_ids)), 3)

        prompt_results.append(
            {
                "prompt": text,
                "seq_len": seq_len,
                "tokens": toks,
                "layers": layers,
                "gen_text": tok.decode(gen_out[0].tolist()),
                "gen_tokens": gen_tokens,
                "unique_ratio": unique_ratio,
                "repeat_ratio": repeat_ratio,
            }
        )

    return {
        "config": cfg,
        "total_params": total_params,
        "completed_epochs": ckpt.get("completed_epochs"),
        "prompts": prompt_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/report-assets/head-compare/data.json")
    parser.add_argument("--out-html", type=Path, default=REPO_ROOT / "demo/single_vs_multi_head.html")
    parser.add_argument("--template", type=Path, default=REPO_ROOT / "tools/single_vs_multi_head_template.html")
    args = parser.parse_args()

    tok = BPETokenizer().load(REPO_ROOT / "data/basic_expanded_10epochs/vocab.json")
    h1 = extract_model_traces(REPO_ROOT / "data/step_lab/h1_d10_epoch4.pth", tok)
    h8 = extract_model_traces(REPO_ROOT / "data/step_lab/h8_d10_epoch4.pth", tok)

    val_losses = {"h1": None, "h8": None}
    step_lab_json = REPO_ROOT / "docs/report-assets/step-lab/data.json"
    if step_lab_json.exists():
        lab = json.loads(step_lab_json.read_text(encoding="utf-8"))
        for r in lab.get("runs", []):
            if r.get("key") == "h1_d10":
                val_losses["h1"] = round(float(r["history"][-1].get("full_val_loss", r["history"][-1]["val_loss"])), 3)
            elif r.get("key") == "h8_d10":
                val_losses["h8"] = round(float(r["history"][-1].get("full_val_loss", r["history"][-1]["val_loss"])), 3)

    payload = {
        "meta": {
            "total_params": h1["total_params"],
            "n_layers": h1["config"]["n_layers"],
            "emb_dim": h1["config"]["emb_dim"],
            "vocab_size": h1["config"]["vocab_size"],
            "val_losses": val_losses,
        },
        "h1": h1,
        "h8": h8,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    args.out_json.write_text(json_str, encoding="utf-8")
    print(f"Wrote JSON: {args.out_json} ({len(json_str) / 1024:.1f} KB)")

    tpl = args.template.read_text(encoding="utf-8")
    if "__HEAD_DATA_JSON__" not in tpl:
        raise ValueError("Template missing __HEAD_DATA_JSON__")
    html_str = tpl.replace("__HEAD_DATA_JSON__", json_str.replace("</", "<\\/"), 1)
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html_str, encoding="utf-8")
    print(f"Wrote HTML: {args.out_html} ({len(html_str) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
