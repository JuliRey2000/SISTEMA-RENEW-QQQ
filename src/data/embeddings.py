"""Embeddings FinBERT congelados sobre `news_all.parquet` y `news_overlap.parquet` (Secciones 6.4 y 9 de la spec).

Para cada artículo se guarda el estado oculto `[CLS]` de la última capa
(768 dims) en un memmap fp16 indexado por `article_id`, y el softmax de los
logits de sentimiento en orden (positive, negative, neutral).
Con `news.text_mode: title` usa `max_tokens: 64` (más rápido).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src.config import Config, data_paths, load_config

log = logging.getLogger(__name__)


class Encoder(Protocol):
    d_emb: int

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]: ...


def resolve_max_tokens(cfg: Config) -> int:
    """Con `text_mode: title` usa `max_tokens: 64`; con `title_summary` usa `cfg.news.max_tokens` (128)."""
    text_mode = str(cfg.news.get("text_mode", "title"))
    if text_mode == "title":
        return 64
    return int(cfg.news.get("max_tokens", 128))


class FinBertEncoder:
    """Envuelve ProsusAI/finbert. fp16 en GPU, fp32 en CPU."""

    LABELS = ("positive", "negative", "neutral")

    def __init__(self, model_name: str = "ProsusAI/finbert", device: str | None = None, max_tokens: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_tokens = max_tokens
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        except TypeError:  # transformers < 4.56 usa torch_dtype
            model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        label2id = {v: k for k, v in id2label.items()}
        self.label_order = [label2id[name] for name in self.LABELS]
        self.d_emb = int(self.model.config.hidden_size)

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        with torch.no_grad():
            enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
            out = self.model(**enc, output_hidden_states=True)
            cls = out.hidden_states[-1][:, 0].float().cpu().numpy().astype(np.float16)
            probs = torch.softmax(out.logits.float(), dim=-1)[:, self.label_order].cpu().numpy().astype(np.float32)
        return cls, probs


def load_embeddings(path: Path) -> np.memmap:
    return np.load(path, mmap_mode="r")


def check_row_is_article_id(ids: np.ndarray, start: int, stop: int) -> None:
    """Verifica el invariante `article_id == fila del memmap` para el tramo [start, stop).

    El memmap se escribe por posición en el marco `news`, pero todos los consumidores
    (`build_article_index`, `compute_candle_mean_cls`, `HybridDataset._text`) leen por
    `article_id`. Si el marco no llega ordenado con `article_id = arange(len(news))`, cada
    artículo quedaría emparejado con el embedding de otro sin que nada fallara.
    """
    expected = np.arange(start, stop)
    ids = np.asarray(ids)
    mismatch = np.flatnonzero(ids != expected)
    if mismatch.size:
        row = start + int(mismatch[0])
        raise ValueError(
            f"El invariante article_id == fila del memmap no se cumple: en la fila {row} se "
            f"esperaba article_id {row} y se encontró {ids[int(mismatch[0])]}. Ordena news por "
            f"article_id y asegúrate de que sea arange(len(news)) antes de calcular embeddings."
        )


def corpus_fingerprint(news: pd.DataFrame, encoder: Encoder) -> str:
    """Huella de lo que determina los embeddings: ids, textos, modelo y `max_tokens`."""
    hasher = hashlib.sha256()
    meta = {
        "model": getattr(encoder, "model_name", type(encoder).__name__),
        "max_tokens": getattr(encoder, "max_tokens", None),
        "d_emb": int(encoder.d_emb),
        "n": int(len(news)),
    }
    hasher.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
    frame = pd.DataFrame({"article_id": news["article_id"].to_numpy(), "text": news["text"].fillna("").astype(str).to_numpy()})
    hasher.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return hasher.hexdigest()


def embed_news(
    news: pd.DataFrame,
    out_dir: Path,
    encoder: Encoder,
    batch_size: int = 256,
    block_size: int = 50_000,
    force: bool = False,
) -> Path:
    """Calcula (o reanuda por bloques) los embeddings de `news` en `out_dir`.

    La reanudación exige que la huella del corpus guardada en `progress.json` coincida con
    la actual. Comparar solo el número de artículos no basta: cambiar `text_mode`, el
    modelo o el texto (p. ej. el arreglo del FOMC) conserva `n` y antes se devolvían los
    embeddings antiguos sin calcular nada. Con `force=True` se reinicia el directorio.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_path = out_dir / "cls_fp16.npy"
    probs_dir = out_dir / "probs_blocks"
    progress_path = out_dir / "progress.json"
    n, d = len(news), int(encoder.d_emb)
    fp = corpus_fingerprint(news, encoder)

    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else None
    stale = progress is not None and (progress.get("n") != n or progress.get("fp") != fp)
    orphan = progress is None and cls_path.exists()
    if stale or orphan:
        if not force:
            raise ValueError(
                f"Los embeddings de {out_dir} no corresponden al corpus actual (cambió el número de artículos, "
                "el texto, el modelo o max_tokens, o falta progress.json). Borra el directorio o usa --force para recalcular."
            )
        log.warning("Embeddings de %s obsoletos: se recalculan desde cero (--force)", out_dir)
        for stale_path in (cls_path, progress_path, out_dir / "probs.parquet"):
            stale_path.unlink(missing_ok=True)
        shutil.rmtree(probs_dir, ignore_errors=True)
        progress = None
    if progress is None:
        # Se escribe antes de crear el memmap: un corte durante el primer bloque debe poder
        # reanudarse sin --force.
        progress = {"next": 0, "n": n, "fp": fp}
        progress_path.write_text(json.dumps(progress), encoding="utf-8")
    mode = "r+" if cls_path.exists() else "w+"
    cls_mm = np.lib.format.open_memmap(cls_path, mode=mode, dtype=np.float16, shape=(n, d))
    if cls_mm.shape != (n, d):
        raise ValueError(f"{cls_path} tiene forma {cls_mm.shape} y se esperaba {(n, d)}; borra el directorio de embeddings")
    probs_dir.mkdir(exist_ok=True)

    texts = news["text"].fillna("").astype(str).tolist()
    ids = news["article_id"].to_numpy()
    for block_start in range(int(progress["next"]), n, block_size):
        block_end = min(block_start + block_size, n)
        probs_rows = []
        for i in range(block_start, block_end, batch_size):
            j = min(i + batch_size, block_end)
            cls, probs = encoder.encode(texts[i:j])
            check_row_is_article_id(ids[i:j], i, j)
            cls_mm[i:j] = cls
            probs_rows.append(probs)
        cls_mm.flush()
        block_probs = np.concatenate(probs_rows)
        pd.DataFrame({
            "article_id": ids[block_start:block_end],
            "p_pos": block_probs[:, 0], "p_neg": block_probs[:, 1], "p_neu": block_probs[:, 2],
        }).to_parquet(probs_dir / f"block_{block_start:09d}.parquet", index=False)
        progress = {"next": block_end, "n": n, "fp": fp}
        tmp_path = progress_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(progress), encoding="utf-8")
        os.replace(str(tmp_path), str(progress_path))
        log.info("Bloque %d-%d completado (%.1f%%)", block_start, block_end, 100 * block_end / n)

    blocks = sorted(probs_dir.glob("block_*.parquet"))
    probs = pd.concat([pd.read_parquet(b) for b in blocks], ignore_index=True).sort_values("article_id").reset_index(drop=True)
    probs.to_parquet(out_dir / "probs.parquet", index=False)
    del cls_mm
    return cls_path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Calcula embeddings FinBERT de news_all.parquet y news_overlap.parquet")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="Recalcula desde cero si los embeddings no corresponden al corpus actual")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    if not paths.news_all.exists():
        raise FileNotFoundError(f"No existe {paths.news_all}; ejecuta antes `python -m src.data.corpus`")
    max_tok = resolve_max_tokens(cfg)
    encoder = FinBertEncoder(cfg.news.finbert_model, max_tokens=max_tok)

    news = pd.read_parquet(paths.news_all, columns=["article_id", "text"])
    cls_main = embed_news(news, paths.emb_dir, encoder, cfg.news.embed_batch_size, cfg.news.block_size, force=args.force)

    if paths.news_overlap.exists():
        overlap = pd.read_parquet(paths.news_overlap, columns=["article_id", "text"])
        if not overlap.empty:
            embed_news(overlap, paths.emb_overlap_dir, encoder, cfg.news.embed_batch_size, cfg.news.block_size, force=args.force)
            from src.data.corpus import evaluate_overlap_calibration, format_overlap_report

            ov_full = pd.read_parquet(paths.news_overlap)
            ov_probs = pd.read_parquet(paths.emb_overlap_dir / "probs.parquet")
            cal = evaluate_overlap_calibration(ov_full, ov_probs)
            rep_path = Path("reports/news_overlap.md")
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(format_overlap_report(cal), encoding="utf-8")

    return cls_main


if __name__ == "__main__":
    main()
