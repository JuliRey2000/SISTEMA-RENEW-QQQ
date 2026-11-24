"""Tests de escritura del memmap, reanudación por bloques y caché local, con un encoder determinista."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import DataPaths, load_config
from src.data.embeddings import embed_news, load_embeddings, resolve_max_tokens
from src.data.synthetic import load_real_bundle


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


def test_resolve_max_tokens_uses_64_for_title_mode():
    cfg_title = load_config("configs/default.yaml", ["news.text_mode=title"])
    assert resolve_max_tokens(cfg_title) == 64
    cfg_sum = load_config("configs/default.yaml", ["news.text_mode=title_summary"])
    assert resolve_max_tokens(cfg_sum) == 128


def test_embed_news_writes_memmap_and_probs(tmp_path):
    news = make_news(5)
    path = embed_news(news, tmp_path, FakeEncoder(), batch_size=2, block_size=3)
    emb = load_embeddings(path)
    assert emb.shape == (5, 4) and emb.dtype == np.float16
    assert emb[3, 0] == 4.0
    probs = pd.read_parquet(tmp_path / "probs.parquet")
    assert probs["article_id"].tolist() == [0, 1, 2, 3, 4]
    assert np.allclose(probs[["p_pos", "p_neg", "p_neu"]].to_numpy()[0], [0.5, 0.3, 0.2])


def test_embed_news_rechaza_article_id_desordenado(tmp_path):
    # R29: si article_id no coincide con la fila del memmap, cada artículo quedaría
    # emparejado con el embedding de otro sin que nada fallara.
    news = make_news(5)
    news["article_id"] = [0, 1, 7, 3, 4]
    with pytest.raises(ValueError, match="fila 2"):
        embed_news(news, tmp_path, FakeEncoder(), batch_size=2, block_size=5)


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


def _write_real_bundle(root: Path) -> None:
    """Escribe el mínimo que `load_real_bundle` necesita leer bajo `root`."""
    (root / "processed").mkdir(parents=True, exist_ok=True)
    (root / "embeddings").mkdir(parents=True, exist_ok=True)
    ts = pd.date_range("2021-01-04 10:00", periods=4, freq="30min", tz="America/New_York")
    pd.DataFrame({
        "ts_close": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 0,
        "session_date": ts.date, "bar_in_session": np.arange(4), "bars_in_session": 4, "imputed": False,
    }).to_parquet(root / "processed" / "qqq_30min.parquet", index=False)
    pd.DataFrame({
        "article_id": [0, 1], "ts_utc": ts[:2].tz_convert("UTC"), "ts_close": ts[1:3],
        "segment": ["company_in", "company_in"], "time_known": [1, 1],
    }).to_parquet(root / "processed" / "news_aligned.parquet", index=False)
    pd.DataFrame({"article_id": [0, 1], "p_pos": [0.5, 0.4], "p_neg": [0.2, 0.3], "p_neu": [0.3, 0.3]}).to_parquet(
        root / "embeddings" / "probs.parquet", index=False)
    np.save(root / "embeddings" / "cls_fp16.npy", np.arange(8, dtype=np.float16).reshape(2, 4))


def test_load_real_bundle_copia_los_embeddings_a_la_cache_local_una_sola_vez(tmp_path, monkeypatch):
    # R30: con data.emb_local_cache definido, cls_fp16.npy se copia a disco local y se mapea
    # la copia; una segunda llamada reutiliza la copia existente sin volver a copiar.
    root, cache = tmp_path / "drive", tmp_path / "local"
    _write_real_bundle(root)
    paths = DataPaths(root=root)

    copias = []
    original_copy2 = shutil.copy2
    monkeypatch.setattr(shutil, "copy2", lambda src, dst: copias.append((src, dst)) or original_copy2(src, dst))

    bundle = load_real_bundle(paths, emb_local_cache=cache)
    copia = cache / "cls_fp16.npy"
    assert copia.exists()
    assert Path(bundle.emb.filename) == copia  # se mapea la copia, no el original
    assert np.array_equal(np.asarray(bundle.emb), np.arange(8, dtype=np.float16).reshape(2, 4))
    assert len(copias) == 1
    del bundle

    bundle2 = load_real_bundle(paths, emb_local_cache=cache)
    assert Path(bundle2.emb.filename) == copia
    assert len(copias) == 1  # mismo tamaño en bytes: no se vuelve a copiar
    del bundle2


def test_load_real_bundle_sin_cache_mapea_desde_la_raiz(tmp_path):
    root = tmp_path / "drive"
    _write_real_bundle(root)
    bundle = load_real_bundle(DataPaths(root=root))
    assert Path(bundle.emb.filename) == root / "embeddings" / "cls_fp16.npy"
    del bundle


def test_embed_news_refuses_stale_embeddings_with_same_number_of_articles(tmp_path):
    """Mismo `n`, textos distintos: antes devolvía los embeddings antiguos sin llamar al encoder."""
    news = pd.DataFrame({"article_id": np.arange(6), "text": [f"t{i}" for i in range(6)]})
    embed_news(news, tmp_path, FakeEncoder(), batch_size=2, block_size=3)
    first = np.array(load_embeddings(tmp_path / "cls_fp16.npy"))

    # Mismo corpus: reanuda sin recalcular ni fallar
    embed_news(news, tmp_path, FakeEncoder(), batch_size=2, block_size=3)

    changed = news.assign(text=[f"otro texto {i}" for i in range(6)])
    with pytest.raises(ValueError, match="no corresponden al corpus actual"):
        embed_news(changed, tmp_path, FakeEncoder(), batch_size=2, block_size=3)
    assert np.array_equal(np.array(load_embeddings(tmp_path / "cls_fp16.npy")), first)

    embed_news(changed, tmp_path, FakeEncoder(), batch_size=2, block_size=3, force=True)
    probs = pd.read_parquet(tmp_path / "probs.parquet")
    assert probs["article_id"].tolist() == list(range(6))
