"""Fixtures compartilhadas: um MovieLens 1M em miniatura, no formato original (separador ::, latin-1)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from opinion.fontes.movielens import GENEROS

FILMES = [
    (1, "Toy Story (1995)", "Animation|Children's|Comedy"),
    (2, "Heat (1995)", "Action|Crime|Thriller"),
    (3, "Alien (1979)", "Horror|Sci-Fi"),
]
USUARIOS = [(1, "F", 1, 10, "48067"), (2, "M", 56, 16, "70072"), (3, "M", 25, 15, "55117")]
NOTAS = [(1, 1, 5, 978300760), (1, 2, 3, 978302109), (2, 2, 4, 978301968), (2, 3, 5, 978300275),
         (3, 3, 2, 978824291)]


def escrever_ml(pasta: Path, filmes=FILMES, usuarios=USUARIOS, notas=NOTAS) -> Path:
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "movies.dat").write_text("\n".join(f"{i}::{t}::{g}" for i, t, g in filmes) + "\n", encoding="latin-1")
    (pasta / "users.dat").write_text("\n".join("::".join(map(str, u)) for u in usuarios) + "\n", encoding="latin-1")
    (pasta / "ratings.dat").write_text("\n".join("::".join(map(str, n)) for n in notas) + "\n", encoding="latin-1")
    return pasta


@pytest.fixture
def mini_ml(tmp_path) -> Path:
    return escrever_ml(tmp_path / "ml-1m")


# três nuvens bem separadas em 18 dimensões (testes de agrupamento)
@pytest.fixture(scope="module")
def nuvens():
    rng = np.random.default_rng(3)
    centros = np.zeros((3, 18))
    centros[0, 0], centros[1, 7], centros[2, 14] = 1, 1, 1
    rotulos = np.repeat([0, 1, 2], 60)
    X = centros[rotulos] + rng.normal(0, 0.05, (180, 18))
    return X, rotulos, centros


def mini_mundo(n=120, semente=0):
    """Três gostos (Drama, Sci-Fi, Comedy); notas futuras concordam mais dentro do mesmo gosto."""
    rng = np.random.default_rng(semente)
    grupos = {"Drama": [f"d{i}" for i in range(20)], "Sci-Fi": [f"s{i}" for i in range(20)],
              "Comedy": [f"c{i}" for i in range(20)]}
    obras = pd.DataFrame([(f, g) for g, fs in grupos.items() for f in fs], columns=["obra_id", "generos"])
    linhas, perfis = [], []
    for u in range(n):
        gosto = list(grupos)[u % 3]
        uid = f"u{u:03d}"
        for j, f in enumerate(rng.choice(obras.obra_id, 30, replace=False)):
            dentro = obras.set_index("obra_id").generos[f] == gosto
            linhas.append((uid, f, 5 if dentro else int(rng.integers(1, 3)),
                           pd.Timestamp("2026-01-01") + pd.Timedelta(hours=j)))
        p = pd.Series(0.05, index=GENEROS)
        p[gosto] = 1 + rng.normal(0, 0.05)
        perfis.append(p / p.sum())
    av = pd.DataFrame(linhas, columns=["usuario_id", "obra_id", "nota", "criado_em"])
    P = pd.DataFrame(perfis, index=[f"u{u:03d}" for u in range(n)])
    P["split"] = np.array(["treino", "validacao", "teste"])[np.arange(n) % 5 % 3]
    return P, av, obras


@pytest.fixture(scope="session")
def modelo_mini(tmp_path_factory):
    """Modelo de produção treinado no mini-mundo, sem MLflow, e os dados que ele usou."""
    from opinion.modelo import producao
    P, av, obras = mini_mundo()
    saida = tmp_path_factory.mktemp("proc")
    r = producao.treinar_producao(registrar=False, perfis=P, avaliacoes=av, obras=obras,
                                  params={"tipo": "kmeans", "k": 3}, saida=saida)
    return {"resumo": r, "perfis": P, "avaliacoes": av, "obras": obras, "saida": saida,
            "modelo": producao.carregar(saida, usar_mlflow=False)}
