"""Carga de configuración YAML con overrides por archivo y por línea de comandos.

`configs/default.yaml` define todas las claves. Otros YAML de `configs/` son
overrides parciales que se fusionan en profundidad sobre el default. Los
overrides de CLI usan notación punto: `model.d_model=16`. El valor se parsea
con YAML para conservar tipos (int, float, bool, listas).
"""
from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class Config:
    """Acceso por atributo a un diccionario anidado: `cfg.model.d_model`."""

    def __init__(self, data: dict[str, Any]):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name not in data:
            raise AttributeError(f"Clave de configuración inexistente: {name}")
        value = data[name]
        return Config(value) if isinstance(value, dict) else value

    def __getitem__(self, name: str) -> Any:
        return getattr(self, name)

    def __contains__(self, name: str) -> bool:
        return name in object.__getattribute__(self, "_data")

    def get(self, name: str, default: Any = None) -> Any:
        return getattr(self, name) if name in self else default

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(object.__getattribute__(self, "_data"))

    def to_flat_dict(self, prefix: str = "") -> dict[str, Any]:
        """Aplana a claves con punto. Las listas se convierten a str para MLflow."""
        flat: dict[str, Any] = {}
        for key, value in object.__getattribute__(self, "_data").items():
            full = f"{prefix}{key}"
            if isinstance(value, dict):
                flat.update(Config(value).to_flat_dict(prefix=f"{full}."))
            elif isinstance(value, list):
                flat[full] = str(value)
            else:
                flat[full] = value
        return flat

    def __repr__(self) -> str:
        return f"Config({object.__getattribute__(self, '_data')!r})"


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Fusión en profundidad: los dicts se combinan, los escalares se reemplazan."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _parse_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ValueError(f"Override inválido, se esperaba clave=valor: {item}")
    key, raw = item.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw.strip())


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
    base_path: str | Path = "configs/default.yaml",
) -> Config:
    """Carga default + YAML parcial + overrides CLI, en ese orden de precedencia."""
    with open(base_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if Path(path).resolve() != Path(base_path).resolve():
        with open(path, encoding="utf-8") as fh:
            data = _deep_update(data, yaml.safe_load(fh) or {})
    for item in overrides or []:
        keys, value = _parse_override(item)
        node = data
        for depth, key in enumerate(keys[:-1]):
            node = node.setdefault(key, {})
            # Descender sobre un escalar (p. ej. `model.d_model.foo=1`) daba un TypeError
            # críptico al asignar; aquí se nombra la clave que corta el descenso.
            if not isinstance(node, dict):
                raise ValueError(
                    f"Override inválido '{item}': la clave '{'.'.join(keys[: depth + 1])}' es un valor "
                    f"escalar ({node!r}), no una sección, así que no se puede descender a '{keys[depth + 1]}'"
                )
        node[keys[-1]] = value
    return Config(data)


def load_secret(name: str, placeholders: tuple[str, ...] = ("TU_KEY_AQUI",)) -> str:
    """Lee un secreto del entorno, de `.env` o de los Secretos de Colab (en ese orden).

    Devuelve cadena vacía si no existe o si sigue siendo el marcador de `.env.example`;
    quien llama decide el mensaje de error. Nunca se registra el valor.
    """
    from dotenv import load_dotenv

    load_dotenv()
    value = os.environ.get(name, "").strip()
    if not value and "google.colab" in sys.modules:
        try:
            from google.colab import userdata

            value = (userdata.get(name) or "").strip()
        except Exception:  # secreto ausente o sin permiso de acceso en el notebook
            value = ""
    if value in placeholders:
        return ""
    return value


@dataclass(frozen=True)
class DataPaths:
    """Rutas de todo lo persistente bajo `data.root` (Sección 3 de la spec)."""

    root: Path

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw" / "qqq_30min"

    @property
    def processed_ohlcv(self) -> Path:
        return self.root / "processed" / "qqq_30min.parquet"

    def raw_1m_dir(self, asset: str = "qqq") -> Path:
        return self.root / "raw" / f"{asset.lower()}_1m"

    def raw_30m_dir(self, asset: str = "qqq") -> Path:
        return self.root / "raw" / f"{asset.lower()}_30min"

    def raw_av_dir(self, asset: str = "qqq", interval: str = "1min") -> Path:
        return self.root / "raw" / "av" / f"{asset.lower()}_{interval.lower()}"

    @property
    def raw_av_news_dir(self) -> Path:
        return self.root / "raw" / "av_news"

    @property
    def raw_nyt_dir(self) -> Path:
        return self.root / "raw" / "nyt"

    @property
    def raw_fomc_dir(self) -> Path:
        return self.root / "raw" / "fomc"

    @property
    def raw_sec_dir(self) -> Path:
        return self.root / "raw" / "sec"

    @property
    def raw_fred_dir(self) -> Path:
        return self.root / "raw" / "fred"

    def processed_ohlcv_for(self, asset: str = "qqq") -> Path:
        return self.root / "processed" / f"{asset.lower()}_30min.parquet"

    @property
    def processed_ohlcv_databento(self) -> Path:
        return self.root / "processed" / "qqq_30min_databento.parquet"

    @property
    def news_ndx(self) -> Path:
        return self.root / "processed" / "news_ndx.parquet"

    @property
    def news_company(self) -> Path:
        return self.root / "processed" / "news_company.parquet"

    @property
    def news_macro(self) -> Path:
        return self.root / "processed" / "news_macro.parquet"

    @property
    def news_all(self) -> Path:
        return self.root / "processed" / "news_all.parquet"

    @property
    def news_av(self) -> Path:
        return self.root / "processed" / "news_av.parquet"

    @property
    def news_overlap(self) -> Path:
        return self.root / "processed" / "news_overlap.parquet"

    @property
    def events(self) -> Path:
        return self.root / "processed" / "events.parquet"

    @property
    def ndx_weights(self) -> Path:
        return self.root / "processed" / "ndx_weights_monthly.parquet"

    @property
    def news_universe(self) -> Path:
        return self.root / "processed" / "news_universe.json"

    @property
    def news_aligned(self) -> Path:
        return self.root / "processed" / "news_aligned.parquet"

    @property
    def emb_dir(self) -> Path:
        return self.root / "embeddings"

    @property
    def emb_overlap_dir(self) -> Path:
        return self.root / "embeddings_overlap"

    @property
    def emb_cls(self) -> Path:
        return self.emb_dir / "cls_fp16.npy"

    @property
    def emb_probs(self) -> Path:
        return self.emb_dir / "probs.parquet"

    @property
    def emb_progress(self) -> Path:
        return self.emb_dir / "progress.json"

    @property
    def features_dir(self) -> Path:
        return self.root / "features"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def ffd_json(self) -> Path:
        return self.artifacts_dir / "ffd.json"

    def fold_dir(self, k: int) -> Path:
        return self.artifacts_dir / f"fold{k}"


def data_paths(cfg: Config) -> DataPaths:
    return DataPaths(root=Path(cfg.data.root))
