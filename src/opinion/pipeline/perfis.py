"""
Etapa 2 — Perfil de gosto de cada usuário e divisão treino/validação/teste.

Perfil = proporção de cada um dos 18 gêneros do MovieLens entre os filmes que a pessoa curtiu
(nota >= 4; quem não tem nenhuma usa as notas >= 3). Cada filme reparte peso 1 entre os seus
gêneros. Só entram notas ANTES de `ate` (regra "só o passado").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from opinion.fontes.movielens import GENEROS

NOTA_RESERVA = 3


def perfil_generos(avaliacoes: pd.DataFrame, obras: pd.DataFrame, ate: pd.Timestamp | None = None,
                   nota_curtida: int = 4) -> pd.DataFrame:
    a = avaliacoes[["usuario_id", "obra_id", "nota", "criado_em"]]
    if ate is not None:
        a = a[pd.to_datetime(a.criado_em) < pd.Timestamp(ate)]
    corte = np.where(a.groupby("usuario_id").nota.transform("max") >= nota_curtida, nota_curtida, NOTA_RESERVA)
    a = a[a.nota >= corte]
    g = obras[["obra_id", "generos"]].assign(genero=lambda d: d.generos.str.split("|")).explode("genero")
    g["peso"] = 1 / g.groupby("obra_id").genero.transform("size")
    m = a.merge(g[["obra_id", "genero", "peso"]], on="obra_id")
    p = m.pivot_table(index="usuario_id", columns="genero", values="peso", aggfunc="sum", fill_value=0.0)
    p = p.reindex(columns=GENEROS, fill_value=0.0)
    p = p.div(p.sum(axis=1), axis=0)
    p.columns.name = None
    return p.sort_index().astype(float)


def dividir_usuarios(usuarios: list[str], fracoes=(0.70, 0.15, 0.15), semente: int = 7) -> dict[str, str]:
    """Holdout por usuário: cada pessoa cai em um só conjunto (sorteio reprodutível)."""
    u = np.array(sorted(usuarios))
    np.random.default_rng(semente).shuffle(u)
    n_tr = round(fracoes[0] * len(u))
    n_va = round(fracoes[1] * len(u))
    rotulo = np.array(["treino"] * n_tr + ["validacao"] * n_va + ["teste"] * (len(u) - n_tr - n_va))
    return dict(zip(u.tolist(), rotulo.tolist()))
