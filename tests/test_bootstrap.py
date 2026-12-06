import pandas as pd
import pytest

from opinion.fontes.movielens import converter
from opinion.gerar_bootstrap import gerar
from opinion.mundo import carregar_config


@pytest.fixture
def cfg():
    c = carregar_config()
    return {**c, "semanas": 2, "encontros_por_dia": 20}


@pytest.fixture
def reais(mini_ml, tmp_path):
    converter(mini_ml, tmp_path / "reais", "2026-07-05")
    return tmp_path / "reais"


def _encontros(saida):
    return pd.read_csv(saida / "pulseira" / "encontros.csv", parse_dates=["inicio"])


def test_encontros_sem_mesma_pessoa(cfg, reais, tmp_path):
    gerar(cfg, reais, tmp_path / "b")
    e = _encontros(tmp_path / "b")
    assert len(e) == 2 * 7 * 20
    assert (e.usuario_a != e.usuario_b).all()


def test_encontros_no_periodo(cfg, reais, tmp_path):
    gerar(cfg, reais, tmp_path / "b")
    e = _encontros(tmp_path / "b")
    inicio = pd.Timestamp(cfg["inicio"])
    assert e.inicio.min() >= inicio
    assert e.inicio.max() < inicio + pd.Timedelta(weeks=cfg["semanas"])


def test_reprodutivel(cfg, reais, tmp_path):
    gerar(cfg, reais, tmp_path / "b1")
    gerar(cfg, reais, tmp_path / "b2")
    for f in ("pulseira/encontros.csv", "pulseira/status.csv", "historico_app/usuarios.csv"):
        assert (tmp_path / "b1" / f).read_bytes() == (tmp_path / "b2" / f).read_bytes()


def test_todas_as_notas_antes_dos_encontros(cfg, reais, tmp_path):
    gerar(cfg, reais, tmp_path / "b")
    notas = pd.read_csv(tmp_path / "b" / "historico_app" / "avaliacoes.csv", parse_dates=["criado_em"])
    assert notas.criado_em.max() < _encontros(tmp_path / "b").inicio.min()


def test_usuarios_com_pulseira(cfg, reais, tmp_path):
    gerar(cfg, reais, tmp_path / "b")
    u = pd.read_csv(tmp_path / "b" / "historico_app" / "usuarios.csv")
    assert list(u.columns) == ["usuario_id", "pulseira_id", "data_cadastro"]
    assert u.pulseira_id.tolist() == ["pl-0001", "pl-0002", "pl-0003"]


def test_fila_da_pulseira_sem_interesses(cfg, reais, tmp_path):
    from embedded.pulseira_virtual import carregar_fila
    r = gerar(cfg, reais, tmp_path / "b")
    fila = carregar_fila(tmp_path / "b" / "pulseira")
    assert len(fila) == r["status"] + 2 * r["encontros"]  # proximidade + encontro encerrado
    assert [t for t, *_ in fila] == sorted(t for t, *_ in fila)
