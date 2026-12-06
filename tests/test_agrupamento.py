import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from opinion.modelo.agrupamento import Agrupador

TIPOS = ["kmeans", "hierarquico", "gmm"]


@pytest.mark.parametrize("tipo", TIPOS)
def test_recupera_tres_grupos(nuvens, tipo):
    X, rotulos, _ = nuvens
    a = Agrupador(tipo, 3).fit(X)
    assert adjusted_rand_score(rotulos, a.tribos(X)) >= 0.95
    assert a.centros_.shape == (3, 18)


@pytest.mark.parametrize("tipo", TIPOS)
def test_pertenca_soma_um(nuvens, tipo):
    X, *_ = nuvens
    p = Agrupador(tipo, 3).fit(X).pertenca(X)
    assert p.shape == (180, 3) and np.allclose(p.sum(axis=1), 1) and (p >= 0).all()


@pytest.mark.parametrize("tipo", TIPOS)
def test_usuario_novo_sem_refit(nuvens, tipo):
    X, rotulos, centros = nuvens
    a = Agrupador(tipo, 3).fit(X)
    tribo_do_grupo_1 = np.bincount(a.tribos(X[rotulos == 1])).argmax()
    novo = centros[[1]] + 0.01
    assert a.tribos(novo)[0] == tribo_do_grupo_1
    assert a.pertenca(novo)[0].argmax() == tribo_do_grupo_1


def test_wcss_cai_com_k(nuvens):
    X, *_ = nuvens
    assert Agrupador("kmeans", 2).fit(X).wcss(X) > Agrupador("kmeans", 3).fit(X).wcss(X)


def test_tipo_desconhecido():
    with pytest.raises(ValueError, match="tipo"):
        Agrupador("knn", 3)
