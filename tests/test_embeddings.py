"""Tests de escritura del memmap y de la reanudación por bloques, con un encoder determinista."""
import numpy as np
import pandas as pd
import pytest

from src.data.embeddings import embed_news, load_embeddings


class FakeEncoder:
    d_emb = 4

    def __init__(self, fail_on_call: int | None = None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def encode(self, texts):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("corte simulado de sesión")
        cls = np.array([[len(t)] * 4 for t in texts], dtype=np.float16)
        probs = np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (len(texts), 1))
        return cls, probs


def make_news(n):
    return pd.DataFrame({"article_id": np.arange(n), "text": ["x" * (i + 1) for i in range(n)]})


def test_embed_news_writes_memmap_and_probs(tmp_path):
    news = make_news(5)
    path = embed_news(news, tmp_path, FakeEncoder(), batch_size=2, block_size=3)
    emb = load_embeddings(path)
    assert emb.shape == (5, 4) and emb.dtype == np.float16
    assert emb[3, 0] == 4.0
    probs = pd.read_parquet(tmp_path / "probs.parquet")
    assert probs["article_id"].tolist() == [0, 1, 2, 3, 4]
    assert np.allclose(probs[["p_pos", "p_neg", "p_neu"]].to_numpy()[0], [0.5, 0.3, 0.2])


def test_embed_news_resumes_from_last_completed_block(tmp_path):
    news = make_news(6)
    # batch_size=1, block_size=2: el bloque 0 usa las llamadas 1 y 2; la llamada 3 falla en el bloque 1
    with pytest.raises(RuntimeError):
        embed_news(news, tmp_path, FakeEncoder(fail_on_call=3), batch_size=1, block_size=2)
    second = FakeEncoder()
    embed_news(news, tmp_path, second, batch_size=1, block_size=2)
    assert second.calls == 4  # solo los artículos 2..5
    emb = load_embeddings(tmp_path / "cls_fp16.npy")
    assert emb[0, 0] == 1.0 and emb[5, 0] == 6.0
    probs = pd.read_parquet(tmp_path / "probs.parquet")
    assert len(probs) == 6
