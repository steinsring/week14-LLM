import torch

from dataset import GPTDatasetV1
from token_cache import load_or_encode_tokens


class TinyTokenizer:
    def __init__(self):
        self.id_to_token = {0: b"a", 1: b"b"}
        self.merges = []
        self.calls = 0

    def __len__(self):
        return len(self.id_to_token)

    def encode(self, text):
        self.calls += 1
        return [0 if c == "a" else 1 for c in text]


def test_cache_hit_avoids_encoding_and_preserves_windows(tmp_path):
    tok = TinyTokenizer()
    path = tmp_path / "tokens.pt"
    ids = load_or_encode_tokens("abab", tok, path)
    assert ids == load_or_encode_tokens("abab", tok, path)
    assert tok.calls == 1
    cached = GPTDatasetV1("", tok, 2, 1, token_ids=ids)
    assert tok.calls == 1
    original = GPTDatasetV1("abab", tok, 2, 1)
    assert len(cached) == len(original) == 2
    for a, b in zip(cached, original):
        assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_cache_invalidates_changed_text(tmp_path):
    tok = TinyTokenizer()
    path = tmp_path / "tokens.pt"
    load_or_encode_tokens("ab", tok, path)
    assert load_or_encode_tokens("ba", tok, path) == [1, 0]
    assert tok.calls == 2


def test_cache_invalidates_changed_vocabulary_or_merges(tmp_path):
    tok = TinyTokenizer()
    path = tmp_path / "tokens.pt"
    load_or_encode_tokens("ab", tok, path)
    tok.id_to_token[1] = b"c"
    load_or_encode_tokens("ab", tok, path)
    tok.merges.append((0, 1))
    load_or_encode_tokens("ab", tok, path)
    assert tok.calls == 3


def test_training_records_completed_epoch_and_restores_optimizer(tmp_path, monkeypatch):
    import train
    from torch.utils.data import DataLoader, TensorDataset

    model = torch.nn.Sequential(torch.nn.Embedding(10, 8), torch.nn.Linear(8, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(torch.tensor([[1, 2, 3, 4]]),
                                     torch.tensor([[2, 3, 4, 5]])), batch_size=1)
    monkeypatch.setattr(train, "generate_and_print_sample", lambda *args: None)
    path = tmp_path / "checkpoint.pth"
    before = model[1].weight.detach().clone()
    train.train_model_simple(model, loader, loader, opt, torch.device("cpu"),
                             num_epochs=1, eval_freq=1, eval_iter=1,
                             start_context="", tokenizer=None, ckpt_path=path,
                             start_epoch=2)
    payload = torch.load(path, weights_only=True)
    assert payload["completed_epochs"] == 3
    assert not torch.equal(before, model[1].weight)
    restored = torch.nn.Sequential(torch.nn.Embedding(10, 8), torch.nn.Linear(8, 10))
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=0.5)
    train.load_checkpoint(restored, restored_opt, path, torch.device("cpu"))
    assert torch.equal(model[1].weight, restored[1].weight)
    assert restored_opt.param_groups[0]["lr"] == 0.01
    assert restored_opt.state
