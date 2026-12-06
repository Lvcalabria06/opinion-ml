"""
Consumidor de inferência (CC7): calcula a compatibilidade de cada encontro assim que a pulseira
detecta a proximidade.

    python -m opinion.inferencia_mqtt

Assina opinion/pulseira/+/proximidade. Para cada mensagem:
  1. valida contra o contrato e traduz os IDs rotativos do dia para os usuários;
  2. monta o perfil de gosto dos dois só com as notas anteriores ao início do encontro;
  3. calcula a compatibilidade com o modelo de produção (`opinion-agrupamento@producao`);
  4. grava em `inferencias` (a API e o dashboard leem dali);
  5. publica o nível em opinion/pulseira/{id}/feedback para as DUAS pulseiras do par
     (nunca para quem está com a pulseira em modo "pausado"). Usuário sem perfil → nível "nenhum".

A ingestão (opinion.ingestao) grava o encontro em paralelo: os dois serviços assinam o MQTT com
client_ids diferentes.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sys
import time

import paho.mqtt.client as mqtt

from opinion import contrato as C
from opinion.db import Banco, agora
from opinion.inferencia import Inferencia, ModeloIndisponivel, SemPerfil, mensagem_feedback

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s [inferencia] %(message)s")
log = logging.getLogger(__name__)

SQL_INSERIR = ("INSERT INTO inferencias (encontro_id, pulseira_id, usuario_a, usuario_b, inicio, local, compatibilidade, "
               "nivel, generos, latencia_ms, enviado, origem, criado_em) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
               "ON CONFLICT DO NOTHING")


def gravar(banco: Banco, r: dict, enviado: bool, origem: str) -> bool:
    cur = banco.executar(SQL_INSERIR, (
        r["encontro_id"], r.get("pulseira_id"), r["usuario_a"], r["usuario_b"], r.get("inicio"), r.get("local"),
        r.get("compatibilidade"), r["nivel_contrato"], "|".join(r.get("generos_conexao", [])), r.get("latencia_ms"),
        int(enviado), origem, agora()))
    return cur.rowcount != 0


def pausado(banco: Banco, usuario: str, ate: str) -> bool:
    m = banco.um("SELECT modo FROM status_pulseira WHERE usuario_id = ? AND ts <= ? ORDER BY ts DESC LIMIT 1",
                 (usuario, ate))
    return bool(m and m[0] == "pausado")


class ConsumidorInferencia:
    def __init__(self, banco: Banco, inferencia: Inferencia):
        self.banco, self.inf = banco, inferencia
        banco.criar_esquema()
        self.stats = {"recebidas": 0, "calculadas": 0, "sinais": 0, "sem_perfil": 0, "rejeitadas": 0, "duplicadas": 0}
        self.cliente = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="opinion-inferencia", clean_session=False)
        self.cliente.on_connect = self.ao_conectar
        self.cliente.on_message = self.ao_receber

    def ao_conectar(self, cliente, _ud, _flags, rc, _props=None):
        if rc != 0:
            log.error("Falha ao conectar no broker (%s)", rc)
            return
        cliente.subscribe(C.filtro("proximidade"), C.QOS)
        log.info("Conectado em %s:%s — calculando %s", C.BROKER_HOST, C.BROKER_PORTA, C.filtro("proximidade"))

    def processar(self, topico: str, texto: str) -> dict | None:
        partes = topico.split("/")
        pulseira = partes[2] if len(partes) == 4 else None
        p = json.loads(texto)
        erro = C.validar("proximidade", p)
        if erro:
            raise ValueError(erro)
        if self.banco.um("SELECT 1 FROM inferencias WHERE encontro_id = ?", (p["encontro_id"],)):
            self.stats["duplicadas"] += 1
            return None
        a, b = self.inf.resolver(p["usuario_a"], p["inicio"]), self.inf.resolver(p["usuario_b"], p["inicio"])
        if a is None or b is None:
            raise ValueError("ID rotativo desconhecido")
        if self.inf.pulseira_de(a) != pulseira:
            raise ValueError("usuario_a não é o dono da pulseira que publicou")
        try:
            r = self.inf.compatibilidade(a, b, instante=p["inicio"])
        except SemPerfil as ex:
            self.stats["sem_perfil"] += 1
            log.info("%s: %s → nível nenhum", p["encontro_id"], ex)
            r = {"usuario_a": a, "usuario_b": b, "compatibilidade": None, "nivel": "nada", "nivel_contrato": "nenhum",
                 "generos_conexao": [], "latencia_ms": None}
        r |= {"encontro_id": p["encontro_id"], "pulseira_id": pulseira, "inicio": p["inicio"], "local": p["local"],
              "nivel": r["nivel_contrato"]}  # no MQTT vale o nível do contrato
        destinos = [(u, self.inf.pulseira_de(u)) for u in (a, b)]
        destinos = [(u, pl) for u, pl in destinos if pl and not pausado(self.banco, u, p["inicio"])]
        if not gravar(self.banco, r, bool(destinos), "mqtt"):
            self.stats["duplicadas"] += 1
            return None
        msg = json.dumps(mensagem_feedback(p["encontro_id"], r), ensure_ascii=False)
        for _, pl in destinos:
            self.cliente.publish(C.topico(pl, "feedback"), msg, qos=C.QOS)
        self.stats["calculadas"] += 1
        self.stats["sinais"] += int(r["nivel_contrato"] != "nenhum")
        log.info("%s %s×%s em %s: %s%% → %s (%s ms)", r["encontro_id"], a, b, r["local"], r["compatibilidade"],
                 r["nivel_contrato"], r["latencia_ms"])
        return r

    def ao_receber(self, _c, _ud, msg):
        self.stats["recebidas"] += 1
        try:
            self.processar(msg.topic, msg.payload.decode("utf-8", "replace"))
        except Exception as ex:      # uma mensagem ruim nunca derruba o serviço
            self.stats["rejeitadas"] += 1
            log.warning("Não calculada (%s): %s", ex, msg.topic)
        if self.stats["recebidas"] % 100 == 0:
            log.info("Progresso: %s", self.stats)

    def rodar(self):
        self.inf.modelo()            # falha cedo se não houver modelo
        self.inf.dados()
        for tentativa in range(30):
            try:
                self.cliente.connect(C.BROKER_HOST, C.BROKER_PORTA, keepalive=30)
                break
            except OSError:
                log.info("Broker indisponível, tentando de novo (%d)...", tentativa + 1)
                time.sleep(2)
        else:
            sys.exit("Não foi possível conectar ao broker MQTT.")

        def parar(*_):
            log.info("Encerrando. Totais: %s", self.stats)
            self.cliente.disconnect()

        signal.signal(signal.SIGINT, parar)
        signal.signal(signal.SIGTERM, parar)
        self.cliente.loop_forever()


def main():
    espera = int(os.getenv("OPINION_ESPERA_MODELO_S", "0"))
    inf = Inferencia()
    for _ in range(max(1, espera // 15)):
        try:
            inf.modelo()
            break
        except ModeloIndisponivel as ex:
            if espera <= 0:
                sys.exit(str(ex))
            log.info("Aguardando o modelo de produção (%s)...", ex)
            time.sleep(15)
    ConsumidorInferencia(Banco(), inf).rodar()


if __name__ == "__main__":
    main()
