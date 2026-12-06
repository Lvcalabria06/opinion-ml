import numpy as np
import pandas as pd

from opinion.modelo.agrupamento import Agrupador
from opinion.modelo.metricas import estabilidade, gosto_futuro, internas


def test_internas_chaves(nuvens):
    X, *_ = nuvens
    m = internas(X, Agrupador("kmeans", 3).fit(X))
    assert set(m) == {"wcss", "silhueta", "davies_bouldin", "calinski_harabasz", "menor_tribo"}
    assert -1 <= m["silhueta"] <= 1 and 0 < m["menor_tribo"] <= 1


def test_estabilidade_alta_em_grupos_claros(nuvens):
    X, *_ = nuvens
    aris = estabilidade(X, "kmeans", {"k": 3})
    assert len(aris) == 5 and np.mean(aris) >= 0.9


def test_gosto_futuro_so_notas_posteriores():
    obras = pd.DataFrame({"obra_id": [f"f{i}" for i in range(10)], "generos": ["Drama"] * 5 + ["Horror"] * 5})
    linhas = []
    for u, deslocamento in (("u1", 0), ("u2", 0)):
        for i in range(10):  # os 7 primeiros (passado) discordam muito; os 3 últimos (futuro) concordam
            nota = (5 if u == "u1" else 3) if i < 7 else 4
            linhas.append((u, f"f{i}", nota, pd.Timestamp("2026-01-01") + pd.Timedelta(days=i + deslocamento)))
    av = pd.DataFrame(linhas, columns=["usuario_id", "obra_id", "nota", "criado_em"])
    perfis = np.eye(18)[[7, 10]]
    ag = Agrupador("kmeans", 2).fit(perfis)
    r = gosto_futuro(av, obras, ["u1", "u2"], ag, fracao_passado=0.7, n_pares=10, min_comuns=1)
    assert len(r) == 1
    assert r.n_comuns.iloc[0] == 3 and r.concordancia.iloc[0] == 1.0
    assert {"usuario_a", "usuario_b", "sobreposicao", "caminhos"} <= set(r.columns)
