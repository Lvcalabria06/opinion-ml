import numpy as np
import pandas as pd
import pytest

from opinion.fontes.movielens import GENEROS
from opinion.pipeline.perfis import dividir_usuarios, perfil_generos

OBRAS = pd.DataFrame({"obra_id": ["f1", "f2", "f3"], "generos": ["Action|Comedy", "Drama", "Horror"]})


def _notas(*linhas):
    return pd.DataFrame(linhas, columns=["usuario_id", "obra_id", "nota", "criado_em"]).assign(
        criado_em=lambda d: pd.to_datetime(d.criado_em))


def test_perfil_soma_um():
    p = perfil_generos(_notas(("u1", "f1", 5, "2026-01-01"), ("u1", "f2", 4, "2026-01-02"),
                              ("u2", "f3", 5, "2026-01-01")), OBRAS)
    assert list(p.columns) == GENEROS
    assert np.allclose(p.sum(axis=1), 1)


def test_filme_reparte_peso():
    p = perfil_generos(_notas(("u1", "f1", 5, "2026-01-01")), OBRAS)
    assert p.loc["u1", "Action"] == pytest.approx(0.5) and p.loc["u1", "Comedy"] == pytest.approx(0.5)


def test_so_o_passado():
    notas = _notas(("u1", "f1", 5, "2026-01-01"), ("u1", "f2", 5, "2026-03-01"))
    ate = pd.Timestamp("2026-03-01")
    p = perfil_generos(notas, OBRAS, ate=ate)
    sem_futuro = perfil_generos(notas[notas.criado_em < ate], OBRAS)
    pd.testing.assert_frame_equal(p, sem_futuro)
    assert p.loc["u1", "Drama"] == 0


def test_cai_para_nota_3():
    p = perfil_generos(_notas(("u1", "f2", 3, "2026-01-01"), ("u1", "f3", 1, "2026-01-01")), OBRAS)
    assert p.loc["u1", "Drama"] == pytest.approx(1)


def test_sem_notas_fica_fora():
    p = perfil_generos(_notas(("u1", "f2", 2, "2026-01-01"), ("u2", "f1", 5, "2026-01-01")), OBRAS)
    assert list(p.index) == ["u2"]


def test_split_sem_sobreposicao_e_proporcoes():
    usuarios = [f"u{i}" for i in range(1000)]
    s = dividir_usuarios(usuarios)
    assert set(s) == set(usuarios)
    c = pd.Series(s).value_counts()
    assert abs(c["treino"] - 700) <= 1 and abs(c["validacao"] - 150) <= 1 and abs(c["teste"] - 150) <= 1
    assert dividir_usuarios(usuarios) == s
