"""
Inferência (CC7): quão compatíveis são duas pessoas que acabaram de se encontrar, e em quê.

`Inferencia` junta:
  * os dados do app (usuários, filmes e notas) do banco operacional, de data/bootstrap ou do staging,
    recarregados periodicamente;
  * o modelo de produção (`opinion-agrupamento@producao` do MLflow, ou a cópia em data/processed/);
  * a MESMA função de perfil do pipeline (`pipeline.perfis.perfil_generos`), só com as notas
    anteriores ao instante do encontro.

É usada pela API (`api/main.py`) e pelo consumidor MQTT (`opinion.inferencia_mqtt`).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import pandas as pd

from opinion import contrato as C
from opinion.fontes.movielens import GENEROS, GENEROS_PT
from opinion.modelo import producao
from opinion.modelo.producao import ModeloIndisponivel
from opinion.pipeline import PASTA_PROCESSADOS, PASTA_STAGING, ingestao
from opinion.pipeline.perfis import perfil_generos

log = logging.getLogger(__name__)

# nível do contrato MQTT -> nome usado na API e no dashboard
NIVEL_API = {"nenhum": "nada", "periferico_leve": "luz_suave", "periferico_perceptivel": "vibra"}

__all__ = ["Inferencia", "ModeloIndisponivel", "SemPerfil", "NIVEL_API", "mensagem_feedback"]


class SemPerfil(LookupError):
    """Usuário desconhecido ou sem nenhuma nota válida antes do instante."""


class Inferencia:
    def __init__(self, fonte: str | None = None, recarregar_s: float | None = None, modelo=None,
                 dados: dict | None = None, pasta_modelo: Path = PASTA_PROCESSADOS, usar_mlflow: bool = True):
        self.fonte = fonte or os.getenv("OPINION_FONTE_INFERENCIA", "banco")
        self.recarregar_s = float(recarregar_s if recarregar_s is not None else os.getenv("OPINION_RECARREGAR_S", 120))
        self.pasta_modelo, self.usar_mlflow = Path(pasta_modelo), usar_mlflow
        self._fixo_modelo, self._fixo_dados = modelo is not None, dados is not None
        self._modelo, self._f = modelo, None
        self._lock = threading.RLock()
        self._f_em = self._modelo_em = 0.0
        if dados is not None:
            self._preparar(dados)

    # ------------------------------------------------------------------ dados
    def _preparar(self, f: dict):
        f = dict(f)
        f["avaliacoes"] = f["avaliacoes"].assign(criado_em=pd.to_datetime(f["avaliacoes"].criado_em, format="ISO8601"))
        self._f = f
        self._perfis = perfil_generos(f["avaliacoes"], f["obras"])  # com todas as notas: vale para "agora"
        self._ultima_nota = f["avaliacoes"].criado_em.max()
        self._usuarios = set(f["usuarios"].usuario_id)
        self._pulseira = f["usuarios"].set_index("usuario_id").pulseira_id
        self._resolvedor = C.ResolvedorTokens(f["usuarios"].usuario_id.tolist())
        self._f_em = time.time()

    def dados(self) -> dict[str, pd.DataFrame]:
        with self._lock:
            if self._f is None or (not self._fixo_dados and time.time() - self._f_em > self.recarregar_s):
                t0 = time.time()
                if self.fonte == "banco":
                    from opinion.db import Banco
                    f = ingestao.carregar_do_banco(Banco())
                elif self.fonte == "arquivos":
                    from opinion.mundo import PASTA_BOOTSTRAP
                    f = ingestao.carregar_de_arquivos(PASTA_BOOTSTRAP)
                else:
                    f = ingestao.ler_staging(PASTA_STAGING)
                self._preparar(f)
                log.info("Dados recarregados de %s em %.1f s (%d usuários)", self.fonte, time.time() - t0,
                         len(self._usuarios))
            return self._f

    def perfis(self) -> pd.DataFrame:
        self.dados()
        return self._perfis

    def pulseira_de(self, usuario: str) -> str | None:
        self.dados()
        return self._pulseira.get(usuario)

    def resolver(self, token: str, quando) -> str | None:
        self.dados()
        return self._resolvedor.resolver(token, pd.Timestamp(quando).to_pydatetime())

    # ----------------------------------------------------------------- modelo
    def modelo(self) -> producao.ModeloCompatibilidade:
        with self._lock:
            if self._modelo is None or (not self._fixo_modelo and time.time() - self._modelo_em > self.recarregar_s):
                try:
                    self._modelo = producao.carregar(self.pasta_modelo, self.usar_mlflow)
                except ModeloIndisponivel:
                    if self._modelo is None:
                        raise
                self._modelo_em = time.time()
            return self._modelo

    # ----------------------------------------------------------------- previsão
    def perfil(self, usuario: str, instante=None) -> pd.Series:
        """Perfil de gosto com as notas anteriores a `instante` (None = todas)."""
        f = self.dados()
        if usuario not in self._usuarios:
            raise SemPerfil(f"usuário desconhecido: {usuario}")
        if instante is not None:
            instante = pd.Timestamp(instante)
            if instante.tzinfo is not None:  # as datas das notas não têm fuso: compara em UTC
                instante = instante.tz_convert("UTC").tz_localize(None)
        if instante is None or pd.Timestamp(instante) > self._ultima_nota:
            p = self._perfis
        else:
            a = f["avaliacoes"]
            p = perfil_generos(a[a.usuario_id == usuario], f["obras"], ate=pd.Timestamp(instante))
        if usuario not in p.index:
            raise SemPerfil(f"{usuario} não tem notas suficientes para um perfil de gosto")
        return p.loc[usuario]

    def tribo(self, modelo, perfil: pd.Series) -> dict:
        t = modelo.tribo(perfil)
        pertenca = modelo.agrupador.pertenca(perfil.reindex(GENEROS).to_numpy(dtype=float)[None, :])[0]
        return {"id": t, "nome": modelo.nomes_tribos()[t], "pertenca": round(float(pertenca[t]), 4)}

    def compatibilidade(self, usuario_a: str, usuario_b: str, instante=None) -> dict:
        t0 = time.time()
        if usuario_a == usuario_b:
            raise ValueError("usuario_a e usuario_b são a mesma pessoa")
        modelo = self.modelo()
        pa, pb = self.perfil(usuario_a, instante), self.perfil(usuario_b, instante)
        c = modelo.comparar(pa, pb)
        return {"usuario_a": usuario_a, "usuario_b": usuario_b, "compatibilidade": c["compatibilidade"],
                "nivel": NIVEL_API[c["nivel"]], "nivel_contrato": c["nivel"],
                "generos_conexao": c["generos_conexao"],
                "tribo_a": self.tribo(modelo, pa), "tribo_b": self.tribo(modelo, pb),
                "perfil_a": {g: round(float(v), 4) for g, v in pa.items()},
                "perfil_b": {g: round(float(v), 4) for g, v in pb.items()},
                "caminhos": c["caminhos"],
                "cortes": {NIVEL_API[n]: v for n, v in c["cortes"].items()},
                "latencia_ms": round(1000 * (time.time() - t0), 1)}


def mensagem_feedback(encontro_id: str, r: dict) -> dict:
    """Sinal enviado às pulseiras do par (tópico feedback)."""
    nivel = r["nivel_contrato"]
    padrao = {"periferico_leve": "luz_suave", "periferico_perceptivel": "vibracao"}.get(nivel, "nenhum")
    if r.get("compatibilidade") is None:
        texto = "Ainda não conhecemos o gosto de um de vocês."
    else:
        generos = " e ".join(GENEROS_PT.get(g, g) for g in r["generos_conexao"][:2]) or "nenhum gênero em comum"
        texto = f"Vocês são {r['compatibilidade']}% compatíveis. Conectam-se por {generos}."
    return {"v": C.VERSAO, "tipo": "compatibilidade", "encontro_id": encontro_id, "nivel": nivel, "padrao": padrao,
            "compatibilidade": r.get("compatibilidade"), "generos": r.get("generos_conexao", []), "mensagem": texto,
            "ts": pd.Timestamp.now().isoformat(timespec="seconds")}
