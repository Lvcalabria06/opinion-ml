import pytest

from opinion.modelo import producao


def test_producao_mini(modelo_mini):
    r = modelo_mini["resumo"]
    assert {"silhueta", "spearman"} <= set(r["teste"])
    assert r["alfa"] in (0, 0.25, 0.5, 0.75, 1)
    u = modelo_mini["perfis"].drop(columns="split").iloc[0]
    c = modelo_mini["modelo"].comparar(u, u)
    assert c["compatibilidade"] == 100 and c["nivel"] == "periferico_perceptivel"
    assert {"compatibilidade", "nivel", "generos_conexao", "tribo_a", "tribo_b", "caminhos", "cortes"} <= set(c)


def test_carregar_sem_modelo(tmp_path):
    with pytest.raises(producao.ModeloIndisponivel):
        producao.carregar(tmp_path, usar_mlflow=False)


def test_pickle_aponta_para_o_modulo(modelo_mini):
    import pickle
    texto = (modelo_mini["saida"] / producao.ARQUIVO).read_bytes()
    assert b"opinion.modelo.producao" in texto and b"__main__" not in texto
