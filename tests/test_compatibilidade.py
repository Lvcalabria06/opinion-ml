import warnings

import numpy as np
import pandas as pd
import pytest

from opinion.fontes.movielens import GENEROS
from opinion.modelo.compatibilidade import Regua, caminhos, nivel, nota_bruta, sobreposicao


def _perfil(**pesos):
    s = pd.Series(0.0, index=GENEROS)
    for g, v in pesos.items():
        s[g.replace("_", "-")] = v
    return s / s.sum()


def test_mesmo_perfil_e_maximo():
    p = _perfil(Drama=0.6, Comedy=0.4)
    assert sobreposicao(np.array([0.2, 0.8]), np.array([0.2, 0.8])) == pytest.approx(1)
    assert caminhos(p, p)[0] == pytest.approx(1)


def test_perfis_disjuntos_zero():
    assert sobreposicao(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0
    assert caminhos(_perfil(Drama=1), _perfil(Horror=1))[0] == 0


def test_generos_que_conectam():
    a = _perfil(Sci_Fi=0.6, Drama=0.3, Comedy=0.1)
    b = _perfil(Sci_Fi=0.5, Comedy=0.4, Horror=0.1)
    score, generos = caminhos(a, b, top=3)
    assert generos[0]["genero"] == "Sci-Fi" and generos[0]["forca"] == pytest.approx(0.3)
    assert [g["genero"] for g in generos] == ["Sci-Fi", "Comedy"]  # só gêneros com força > 0
    assert 0 < score < 1


def test_nota_bruta_mistura():
    assert nota_bruta(0.2, 0.8, 0.25) == pytest.approx(0.25 * 0.2 + 0.75 * 0.8)


def test_regua_percentis():
    r = Regua().ajustar(np.arange(100, dtype=float))
    assert r.percentil(49.5) == 50
    assert r.percentil(0) == 0 and r.percentil(-3) == 0
    assert r.percentil(1000) == 100


def test_nivel_cortes():
    cortes = {"periferico_leve": 70, "periferico_perceptivel": 90}
    assert nivel(69, cortes) == "nenhum"
    assert nivel(70, cortes) == "periferico_leve"
    assert nivel(90, cortes) == "periferico_perceptivel"


def test_perfil_zero_nao_divide():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert caminhos(pd.Series(0.0, index=GENEROS), _perfil(Drama=1)) == (0.0, [])
