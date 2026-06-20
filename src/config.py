from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = Path("config/project.json")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuracao nao encontrada: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    for section in ("collection", "retrieval", "evaluation"):
        if section not in config:
            raise ValueError(f"Secao obrigatoria ausente na configuracao: {section}")
    return config

