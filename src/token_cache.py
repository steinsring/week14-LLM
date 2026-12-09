"""제공 tokenizer의 encode 결과를 저장·재사용하는 실행 보조 코드."""
import hashlib
import json
import time
from pathlib import Path

import torch


def load_or_encode_tokens(text, tokenizer, cache_path):
    """원문·vocabulary·merge 순서가 같을 때만 저장한 토큰을 사용합니다."""
    path = Path(cache_path)
    vocab = {
        "tokens": [(i, list(b)) for i, b in sorted(tokenizer.id_to_token.items())],
        "merges": tokenizer.merges,
    }
    fingerprint = {
        "version": 1,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(
            json.dumps(vocab, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        ids = payload.get("token_ids")
        if (payload.get("fingerprint") == fingerprint and isinstance(ids, torch.Tensor)
                and ids.dtype == torch.long and ids.ndim == 1
                and (ids.numel() == 0 or (ids.min() >= 0 and ids.max() < len(tokenizer)))):
            print(f"token cache HIT: {path} ({ids.numel():,} tokens)", flush=True)
            return ids.tolist()
        print(f"token cache mismatch: {path}; encoding again", flush=True)

    print(f"token cache MISS: {path}; encoding {len(text):,} chars", flush=True)
    started = time.perf_counter()
    ids = tokenizer.encode(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"fingerprint": fingerprint, "token_ids": torch.tensor(ids, dtype=torch.long)},
               temporary)
    temporary.replace(path)
    print(f"token cache SAVED: {path} ({len(ids):,} tokens, "
          f"{time.perf_counter() - started:.1f}s)", flush=True)
    return ids
