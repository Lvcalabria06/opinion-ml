"""
Métricas do agrupamento (CC3, CC5 e CC6).

  internas       WCSS, silhueta, Davies-Bouldin, Calinski-Harabasz e a menor tribo (fração).
  estabilidade   ARI entre o agrupamento de cada fold e o do conjunto inteiro (k-fold de usuários).
  gosto_futuro   verificação complementar (não mede acerto do agrupamento): com o perfil formado pelas
                 notas do PASSADO de cada pessoa, a compatibilidade acompanha o quanto o par concorda
                 nas notas FUTURAS dos filmes que os dois avaliaram?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import KFold

from opinion.modelo.agrupamento import Agrupador
from opinion.pipeline.perfis import perfil_generos


def internas(X: np.ndarray, agrupador: Agrupador, amostra: int = 3000, semente: int = 7) -> dict:
    X = np.asarray(X, dtype=float)
    t = agrupador.tribos(X)
    tamanhos = np.bincount(t, minlength=agrupador.k)
    m = {"wcss": agrupador.wcss(X), "menor_tribo": float(tamanhos.min() / len(X))}
    if len(np.unique(t)) < 2:  # tudo numa tribo só: as métricas de separação não existem
        return {**m, "silhueta": -1.0, "davies_bouldin": float("inf"), "calinski_harabasz": 0.0}
    m["silhueta"] = float(silhouette_score(X, t, sample_size=min(amostra, len(X)), random_state=semente))
    m["davies_bouldin"] = float(davies_bouldin_score(X, t))
    m["calinski_harabasz"] = float(calinski_harabasz_score(X, t))
    return m


def estabilidade(X: np.ndarray, tipo: str, params: dict, folds: int = 5, semente: int = 7) -> list[float]:
    """ARI das tribos de todos os usuários segundo o modelo de cada fold x segundo o modelo completo."""
    X = np.asarray(X, dtype=float)
    params = dict(params)
    k = params.pop("k")
    referencia = Agrupador(tipo, k, semente=semente, **params).fit(X).tribos(X)
    aris = []
    for treino, _ in KFold(folds, shuffle=True, random_state=semente).split(X):
        t = Agrupador(tipo, k, semente=semente, **params).fit(X[treino]).tribos(X)
        aris.append(float(adjusted_rand_score(referencia, t)))
    return aris


def componentes(Pa: np.ndarray, Pb: np.ndarray, agrupador: Agrupador) -> tuple[np.ndarray, np.ndarray]:
    """Sobreposição das tribos e cosseno (caminhos) para vários pares de perfis de uma vez."""
    sobrep = np.minimum(agrupador.pertenca(Pa), agrupador.pertenca(Pb)).sum(axis=1)
    norma = np.linalg.norm(Pa, axis=1) * np.linalg.norm(Pb, axis=1)
    cos = np.divide((Pa * Pb).sum(axis=1), norma, out=np.zeros(len(Pa)), where=norma > 0)
    return sobrep, cos


def pares_futuros(avaliacoes: pd.DataFrame, obras: pd.DataFrame, usuarios: list[str], fracao_passado: float = 0.7,
                  n_pares: int = 20000, min_comuns: int = 5, semente: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perfis do passado (primeiros `fracao_passado` das notas de cada usuário, por data) e pares com
    pelo menos `min_comuns` filmes avaliados pelos dois no futuro, com a concordância 1 − |Δnota|/4."""
    a = avaliacoes[avaliacoes.usuario_id.isin(usuarios)].sort_values(["usuario_id", "criado_em"], kind="mergesort")
    posicao = a.groupby("usuario_id").cumcount()
    total = a.groupby("usuario_id").usuario_id.transform("size")
    passado = posicao < np.floor(fracao_passado * total)
    perfis = perfil_generos(a[passado], obras)
    futuro = a[~passado & a.usuario_id.isin(perfis.index)]

    ids = perfis.index.to_numpy()
    filmes = {f: i for i, f in enumerate(futuro.obra_id.unique())}
    R = np.zeros((len(ids), len(filmes)), dtype=np.int8)
    linha = {u: i for i, u in enumerate(ids)}
    R[futuro.usuario_id.map(linha).to_numpy(), futuro.obra_id.map(filmes).to_numpy()] = futuro.nota.to_numpy()

    rng = np.random.default_rng(semente)
    n_possiveis = len(ids) * (len(ids) - 1) // 2
    if n_possiveis <= n_pares:
        ia, ib = np.triu_indices(len(ids), k=1)
    else:
        ia, ib = rng.integers(0, len(ids), (2, int(n_pares * 1.2)))
        ok = ia < ib
        ia, ib = np.unique(np.stack([ia[ok], ib[ok]]), axis=1)[:, :n_pares]
    linhas = []
    for ini in range(0, len(ia), 2000):
        A, B = R[ia[ini:ini + 2000]], R[ib[ini:ini + 2000]]
        comum = (A > 0) & (B > 0)
        n = comum.sum(axis=1)
        dif = np.where(comum, np.abs(A.astype(np.int16) - B), 0).sum(axis=1)
        conc = np.divide(dif, 4 * n, out=np.zeros(len(n)), where=n > 0)
        linhas.append(pd.DataFrame({"usuario_a": ids[ia[ini:ini + 2000]], "usuario_b": ids[ib[ini:ini + 2000]],
                                    "n_comuns": n, "concordancia": 1 - conc}))
    pares = pd.concat(linhas, ignore_index=True) if linhas else pd.DataFrame(
        columns=["usuario_a", "usuario_b", "n_comuns", "concordancia"])
    return perfis, pares[pares.n_comuns >= min_comuns].reset_index(drop=True)


def gosto_futuro(avaliacoes: pd.DataFrame, obras: pd.DataFrame, usuarios: list[str], agrupador: Agrupador,
                 fracao_passado: float = 0.7, n_pares: int = 20000, min_comuns: int = 5,
                 semente: int = 7) -> pd.DataFrame:
    """Pares com concordância futura e os dois componentes da compatibilidade (do perfil do passado)."""
    perfis, pares = pares_futuros(avaliacoes, obras, usuarios, fracao_passado, n_pares, min_comuns, semente)
    s, c = componentes(perfis.loc[pares.usuario_a].to_numpy(), perfis.loc[pares.usuario_b].to_numpy(), agrupador)
    return pares.assign(sobreposicao=s, caminhos=c)
