"""Leitor do MovieLens 1M (fontes/movielens.py)."""
from __future__ import annotations

import pandas as pd
import pytest

from opinion.fontes.movielens import GENEROS, converter


def test_converte_esquema(mini_ml, tmp_path):
    r = converter(mini_ml, tmp_path / "saida", "2026-07-05")
    u = pd.read_csv(tmp_path / "saida" / "usuarios.csv")
    o = pd.read_csv(tmp_path / "saida" / "obras.csv")
    a = pd.read_csv(tmp_path / "saida" / "avaliacoes.csv")
    assert list(u.columns) == ["usuario_id", "idade", "sexo", "profissao"]
    assert list(o.columns) == ["obra_id", "titulo", "midia", "generos", "popularidade"]
    assert list(a.columns) == ["avaliacao_id", "usuario_id", "obra_id", "nota", "criado_em"]
    assert u.usuario_id.iloc[0] == "usr-0001"
    assert o.set_index("obra_id").loc["ml-1", "generos"] == "Animation|Children's|Comedy"
    assert (o.midia == "filme").all()
    assert r == {"usuarios": 3, "obras": 3, "avaliacoes": 5, "generos": 3 + 3 + 2}


def test_dezoito_generos():
    assert len(GENEROS) == 18 and GENEROS[0] == "Action" and GENEROS[-1] == "Western"


def test_ordem_das_datas_preservada(mini_ml, tmp_path):
    converter(mini_ml, tmp_path / "saida", "2026-07-05")
    a = pd.read_csv(tmp_path / "saida" / "avaliacoes.csv", parse_dates=["criado_em"])
    original = pd.to_datetime(pd.Series([978300760, 978302109, 978301968, 978300275, 978824291]), unit="s")
    assert (a.criado_em - a.criado_em.min()).tolist() == sorted((original - original.min()).tolist())
    assert a.criado_em.max() == pd.Timestamp("2026-07-05")


def test_pasta_ausente_explica(tmp_path):
    with pytest.raises(FileNotFoundError, match="ml-1m"):
        converter(tmp_path / "nao_existe", tmp_path / "saida", "2026-07-05")
