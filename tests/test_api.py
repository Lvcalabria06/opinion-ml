import pandas as pd
import pytest
from fastapi.testclient import TestClient

from opinion.inferencia import Inferencia


def _dados(m):
    usuarios = pd.DataFrame({"usuario_id": m["perfis"].index})
    usuarios["pulseira_id"] = "pl-" + usuarios.usuario_id.str[1:]
    return {"usuarios": usuarios, "avaliacoes": m["avaliacoes"], "obras": m["obras"]}


@pytest.fixture
def cliente(modelo_mini, tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path.as_posix()}/t.db")
    import api.main as api
    monkeypatch.setattr(api, "_banco", None)
    monkeypatch.setattr(api, "_inf", Inferencia(modelo=modelo_mini["modelo"], dados=_dados(modelo_mini)))
    return TestClient(api.app)


def test_compatibilidade_formato(cliente):
    r = cliente.post("/compatibilidade", json={"usuario_a": "u000", "usuario_b": "u003"})
    assert r.status_code == 200
    j = r.json()
    assert {"usuario_a", "usuario_b", "compatibilidade", "nivel", "generos_conexao", "tribo_a", "tribo_b",
            "perfil_a", "perfil_b", "caminhos", "cortes"} <= set(j)
    assert 0 <= j["compatibilidade"] <= 100 and j["nivel"] in {"nada", "luz_suave", "vibra"}
    assert set(j["tribo_a"]) == {"id", "nome", "pertenca"} and j["cortes"] == {"luz_suave": 70, "vibra": 90}
    assert j["generos_conexao"][0] == "Drama"  # u000 e u003 têm o mesmo gosto (Drama)


def test_mesma_pessoa_422(cliente):
    assert cliente.post("/compatibilidade", json={"usuario_a": "u000", "usuario_b": "u000"}).status_code == 422


def test_usuario_inexistente_404(cliente):
    assert cliente.post("/compatibilidade", json={"usuario_a": "u000", "usuario_b": "x999"}).status_code == 404
    assert cliente.get("/usuarios/x999").status_code == 404
    assert cliente.get("/usuarios/u000").json()["tribo"]["id"] >= 0


def test_sem_modelo_503_e_saude_200(modelo_mini, tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path.as_posix()}/t.db")
    import api.main as api
    monkeypatch.setattr(api, "_banco", None)
    monkeypatch.setattr(api, "_inf", Inferencia(dados=_dados(modelo_mini), pasta_modelo=tmp_path, usar_mlflow=False))
    c = TestClient(api.app)
    assert c.post("/compatibilidade", json={"usuario_a": "u000", "usuario_b": "u001"}).status_code == 503
    s = c.get("/saude")
    assert s.status_code == 200 and s.json()["modelo"].startswith("indisponível")


def test_tribos_e_mapa(cliente, modelo_mini):
    t = cliente.get("/tribos").json()
    assert sum(x["tamanho"] for x in t) == len(modelo_mini["perfis"])
    assert {"id", "nome", "cor", "tamanho", "generos_principais", "perfil_medio"} <= set(t[0])
    m = cliente.get("/mapa", params={"amostra": 50}).json()
    assert len(m["pontos"]) == 50 and {"usuario", "x", "y", "tribo"} <= set(m["pontos"][0])


def test_instante_com_fuso(cliente):
    # um instante com fuso (Z ou -03:00) não pode quebrar a comparação com as datas das notas
    for instante in ("2030-01-01T12:00:00Z", "2030-01-01T09:00:00-03:00"):
        r = cliente.post("/compatibilidade", json={"usuario_a": "u000", "usuario_b": "u003", "instante": instante})
        assert r.status_code == 200, r.text


def test_saude_le_estado_de_treino_do_airflow(cliente, tmp_path, monkeypatch):
    import json

    import api.main as api

    monkeypatch.setattr(api, "PASTA_PROCESSADOS", tmp_path)
    arquivo = tmp_path / "estado_treino_airflow.json"
    data = "2026-12-07T13:56:15+00:00"
    for gravado in ("TaskInstanceState.SUCCESS", "success"):
        arquivo.write_text(json.dumps({"estado": gravado, "data": data}))
        assert cliente.get("/saude").json()["airflow"] == {"estado": "success", "data": data}


def test_encontro_exibe_sinal_gravado_e_respeita_pulseira_pausada(cliente):
    from api.main import banco
    from opinion.inferencia_mqtt import gravar

    db = banco()
    inicio = "2030-01-01T12:00:00"
    db.executar("INSERT INTO usuarios (usuario_id) VALUES (?)", ("u003",))
    db.executar("INSERT INTO status_pulseira (usuario_id, modo, ts) VALUES (?, ?, ?)",
                ("u003", "pausado", inicio))
    gravar(db, {"encontro_id": "e-demo", "usuario_a": "u000", "usuario_b": "u003", "inicio": inicio,
                "compatibilidade": 97, "nivel_contrato": "periferico_perceptivel",
                "generos_conexao": ["Drama"], "latencia_ms": 3.5}, enviado=True, origem="mqtt")

    resumo = cliente.get("/encontros/recentes", params={"detalhes": False}).json()[0]
    assert resumo["compatibilidade"] == 97 and "perfil_a" not in resumo
    detalhe = cliente.get("/encontros/e-demo").json()
    assert detalhe["compatibilidade"] == 97 and detalhe["perfil_a"]
    assert detalhe["niveis_pulseiras"] == {"a": "vibra", "b": "nada"}
    metrica = cliente.get("/indicadores").json()
    assert metrica["pct_por_nivel"]["vibra"] == 100
    assert metrica["latencia_media_ms"] == 3.5
