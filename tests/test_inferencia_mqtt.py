import json

import pandas as pd
import pytest

from opinion import contrato as C
from opinion.db import Banco
from opinion.inferencia import Inferencia
from opinion.inferencia_mqtt import ConsumidorInferencia


class ClienteFalso:
    def __init__(self):
        self.publicadas = []

    def publish(self, topico, texto, qos=0):
        self.publicadas.append((topico, json.loads(texto)))


@pytest.fixture
def consumidor(modelo_mini, tmp_path):
    usuarios = pd.DataFrame({"usuario_id": list(modelo_mini["perfis"].index) + ["semnotas"]})
    usuarios["pulseira_id"] = "pl-" + usuarios.usuario_id
    inf = Inferencia(modelo=modelo_mini["modelo"],
                     dados={"usuarios": usuarios, "avaliacoes": modelo_mini["avaliacoes"], "obras": modelo_mini["obras"]})
    c = ConsumidorInferencia(Banco(f"sqlite:///{tmp_path.as_posix()}/t.db"), inf)
    c.cliente = ClienteFalso()
    return c


def _proximidade(a, b, eid="e-1"):
    inicio = "2026-07-10T20:00:00"
    dia = pd.Timestamp(inicio).date()
    return {"v": C.VERSAO, "encontro_id": eid, "usuario_a": C.token_do_dia(a, dia),
            "usuario_b": C.token_do_dia(b, dia), "inicio": inicio, "local": "cinema"}


def test_consumidor_publica_feedback(consumidor):
    r = consumidor.processar(C.topico("pl-u000", "proximidade"), json.dumps(_proximidade("u000", "u003")))
    assert r["nivel"] in C.NIVEIS_FEEDBACK
    topicos = [t for t, _ in consumidor.cliente.publicadas]
    assert topicos == [C.topico("pl-u000", "feedback"), C.topico("pl-u003", "feedback")]
    assert consumidor.cliente.publicadas[0][1]["nivel"] == r["nivel"]
    linha = consumidor.banco.um("SELECT usuario_a, usuario_b, compatibilidade, nivel FROM inferencias")
    assert linha[:2] == ("u000", "u003") and linha[3] == r["nivel"]
    # a mesma mensagem de novo não gera nova inferência
    assert consumidor.processar(C.topico("pl-u000", "proximidade"), json.dumps(_proximidade("u000", "u003"))) is None


def test_consumidor_usuario_sem_perfil_manda_nenhum(consumidor):
    r = consumidor.processar(C.topico("pl-u000", "proximidade"), json.dumps(_proximidade("u000", "semnotas", "e-2")))
    assert r["nivel"] == "nenhum" and r["compatibilidade"] is None
    assert consumidor.cliente.publicadas[0][1]["nivel"] == "nenhum"


def test_consumidor_rejeita_dono_errado(consumidor):
    with pytest.raises(ValueError):
        consumidor.processar(C.topico("pl-u001", "proximidade"), json.dumps(_proximidade("u000", "u003", "e-3")))
