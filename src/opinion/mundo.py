"""
Peças do "mundo simulado" usadas pelo gerador do bootstrap e pela pulseira virtual (modo ao vivo):
caminhos do projeto, configuração da simulação e o sorteio de um encontro.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

# raiz do repositório (src/opinion/mundo.py -> ../..); OPINION_HOME vale quando o pacote roda fora dela (Docker)
RAIZ = Path(os.getenv("OPINION_HOME") or Path(__file__).resolve().parents[2])
CONFIG_PADRAO = RAIZ / "config" / "simulacao.yaml"
PASTA_BOOTSTRAP = RAIZ / "data" / "bootstrap"


def carregar_config(caminho: str | Path = CONFIG_PADRAO) -> dict:
    return yaml.safe_load(Path(caminho).read_text(encoding="utf-8"))


def sortear_encontro(rng: np.random.Generator, n_usuarios: int, cfg: dict) -> tuple[int, int, str, int, float]:
    """Um encontro ao acaso: (índice de A, índice de B, local, duração em s, RSSI médio em dBm).

    O par é uniforme entre os usuários: o encontro não depende do gosto."""
    a, b = rng.choice(n_usuarios, size=2, replace=False)
    locais = cfg["locais"]
    local = str(rng.choice(list(locais), p=np.array(list(locais.values())) / sum(locais.values())))
    dur = int(rng.integers(cfg["duracao_s"]["min"], cfg["duracao_s"]["max"] + 1))
    rssi = round(float(rng.uniform(cfg["rssi"]["min"], cfg["rssi"]["max"])), 1)
    return int(a), int(b), local, dur, rssi
