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


def test_producao_usa_tau_e_alfa_da_config(modelo_mini):
    # τ e α são decisão de projeto (D-020), lidos da config; não há mais busca pelo gosto futuro
    from opinion.modelo import config
    r, comp = modelo_mini["resumo"], config()["compatibilidade"]
    assert r["tau"] == comp["tau"] and r["alfa"] == comp["alfa"]
    assert "busca_tau_alfa" not in r
    assert modelo_mini["modelo"].agrupador.tau == comp["tau"]


def test_compatibilidade_vem_so_das_tribos(modelo_mini):
    # com α = 1, a nota do par é a sobreposição das pertenças às tribos: o cosseno não entra
    P = modelo_mini["perfis"].drop(columns="split")
    m = modelo_mini["modelo"]
    from opinion.modelo.compatibilidade import sobreposicao
    for i, j in [(0, 1), (0, 7), (3, 11), (5, 40)]:
        c = m.comparar(P.iloc[i], P.iloc[j])
        pa, pb = (m.agrupador.pertenca(P.iloc[[x]].to_numpy())[0] for x in (i, j))
        assert c["nota_bruta"] == c["sobreposicao"]
        assert c["compatibilidade"] == m.regua.percentil(sobreposicao(pa, pb))


def test_mesma_tribo_mais_compativel(modelo_mini):
    P = modelo_mini["perfis"].drop(columns="split").iloc[:45]
    m = modelo_mini["modelo"]
    tribo = [m.tribo(P.iloc[i]) for i in range(len(P))]
    mesma, outra = [], []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            (mesma if tribo[i] == tribo[j] else outra).append(m.comparar(P.iloc[i], P.iloc[j])["compatibilidade"])
    assert mesma and outra
    assert sum(mesma) / len(mesma) > sum(outra) / len(outra) + 30
