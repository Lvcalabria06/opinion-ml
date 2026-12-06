"""
Compatibilidade de um par (CC3): quanto duas pessoas combinam nos filmes, e em quê.

  sobreposição  Σ min(pertença_A, pertença_B): o quanto as duas estão nas mesmas tribos.
  caminhos      usuário → gênero → usuário: cosseno entre os perfis; cada gênero contribui com
                perfil_A × perfil_B, e os mais fortes são "os gêneros que conectam".
  nota bruta    α·sobreposição + (1−α)·caminhos.
  régua         a nota bruta vira percentil entre pares sorteados do treino ("mais compatíveis
                que X% dos pares"); é a compatibilidade mostrada, 0–100%.
  nível         o percentil vira o sinal da pulseira pelos cortes (≥ 70 luz suave, ≥ 90 vibra).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sobreposicao(pa: np.ndarray, pb: np.ndarray) -> float:
    return float(np.minimum(pa, pb).sum())


def caminhos(perfil_a: pd.Series, perfil_b: pd.Series, top: int = 3) -> tuple[float, list[dict]]:
    a, b = perfil_a.to_numpy(dtype=float), perfil_b.reindex(perfil_a.index).to_numpy(dtype=float)
    norma = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norma == 0:
        return 0.0, []
    forca = pd.Series(a * b, index=perfil_a.index)
    forca = forca[forca > 0].sort_values(ascending=False, kind="mergesort").head(top)
    return float((a * b).sum() / norma), [{"genero": g, "forca": round(float(v), 4)} for g, v in forca.items()]


def nota_bruta(sobrep: float, cam: float, alfa: float) -> float:
    return float(alfa * sobrep + (1 - alfa) * cam)


class Regua:
    """101 quantis (0%, 1%, …, 100%) das notas brutas de pares de referência."""

    def __init__(self, quantis: list[float] | None = None):
        self.quantis_ = None if quantis is None else np.asarray(quantis, dtype=float)

    def ajustar(self, notas: np.ndarray) -> "Regua":
        self.quantis_ = np.quantile(np.asarray(notas, dtype=float), np.linspace(0, 1, 101))
        return self

    def percentil(self, nota: float) -> int:
        return int(np.clip(np.searchsorted(self.quantis_, nota, side="right") - 1, 0, 100))


def nivel(percentil: int, cortes: dict) -> str:
    """Nível de feedback do contrato MQTT para um percentil de compatibilidade."""
    if percentil >= cortes["periferico_perceptivel"]:
        return "periferico_perceptivel"
    if percentil >= cortes["periferico_leve"]:
        return "periferico_leve"
    return "nenhum"
