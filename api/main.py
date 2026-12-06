"""
API do OpiniON (CC7): quão compatíveis são duas pessoas que se encontraram, e em quê.

    uvicorn api.main:app --host 0.0.0.0 --port 8000        # da raiz do repositório
    http://localhost:8000/docs                             # documentação interativa (Swagger)

Rotas (contrato da especificação do dashboard, seção 10)
  GET  /saude                  estado da API, do banco e do modelo
  POST /compatibilidade        compatibilidade de um par de usuários (0–100%, nível, gêneros, tribos, caminhos)
  GET  /encontros/recentes     últimos encontros calculados pelo consumidor MQTT, no formato de /compatibilidade
  GET  /usuarios/{id}          perfil (18 gêneros), tribo, pertença, idade e sexo
  GET  /tribos                 tribos de gosto: nome, cor, tamanho, gêneros principais, perfil médio
  GET  /mapa?amostra=2000      projeção 2D (PCA) dos perfis, com a tribo de cada ponto
  GET  /modelo                 métricas por k, comparação, estabilidade, Optuna, cortes e gosto futuro
  GET  /dados/resumo           números e distribuições da análise de dados
  GET  /indicadores            encontros por minuto, % por nível, latência e erros

O perfil usa a mesma função do pipeline (só notas anteriores ao instante); o modelo é o de produção
(`opinion-agrupamento@producao` no MLflow, ou a cópia em data/processed/).
"""
from __future__ import annotations

import logging
import os
import threading
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from opinion.db import Banco
from opinion.fontes import PASTA_REAIS
from opinion.fontes.movielens import GENEROS
from opinion.indicadores import calcular as calcular_indicadores
from opinion.inferencia import NIVEL_API, Inferencia, ModeloIndisponivel, SemPerfil
from opinion.modelo import ler_resultados

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s [api] %(message)s")

app = FastAPI(title="OpiniON — API de compatibilidade",
              description="Quão compatíveis são os gostos de filmes de duas pessoas que se encontraram, e em quê "
                          "(agrupamento sobre o MovieLens 1M).", version="2.0.0")
_inf: Inferencia | None = None
_banco: Banco | None = None
_cache: dict = {}
_lock = threading.Lock()

# uma cor fixa por tribo, igual em todas as telas do dashboard
CORES = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#EECA3B", "#B279A2", "#FF9DA6",
         "#9D755D", "#BAB0AC", "#2F4B7C", "#D45087", "#A05195", "#665191", "#FFA600"]


def inf() -> Inferencia:
    global _inf
    if _inf is None:
        _inf = Inferencia()
    return _inf


def banco() -> Banco:
    global _banco
    if _banco is None:
        _banco = Banco()
        _banco.criar_esquema()
    return _banco


def _modelo():
    try:
        return inf().modelo()
    except ModeloIndisponivel as ex:
        raise HTTPException(503, str(ex))


def _demografia() -> pd.DataFrame | None:
    """Idade, sexo e profissão do MovieLens: só para descrição, não entram no modelo."""
    if "demografia" not in _cache:
        arq = PASTA_REAIS / "movielens" / "usuarios.csv"
        _cache["demografia"] = pd.read_csv(arq).set_index("usuario_id") if arq.is_file() else None
    return _cache["demografia"]


def _tribos_de_todos() -> tuple[pd.DataFrame, np.ndarray]:
    modelo, p = _modelo(), inf().perfis()
    chave = (id(modelo), id(p))
    if _cache.get("tribos_chave") != chave:
        _cache["tribos"] = modelo.agrupador.tribos(p[GENEROS].to_numpy())
        _cache["tribos_chave"] = chave
    return p, _cache["tribos"]


# ---------------------------------------------------------------- esquemas
class Par(BaseModel):
    usuario_a: str = Field(..., examples=["usr-0012"])
    usuario_b: str = Field(..., examples=["usr-0345"])
    instante: str | None = Field(None, description="ISO-8601: só notas anteriores entram no perfil; padrão: agora")


# ---------------------------------------------------------------- rotas
@app.get("/")
def raiz():
    return {"servico": "OpiniON — API de compatibilidade", "documentacao": "/docs",
            "rotas": ["/saude", "/compatibilidade", "/encontros/recentes", "/usuarios/{id}", "/tribos", "/mapa",
                      "/modelo", "/dados/resumo", "/indicadores"]}


@app.get("/saude")
def saude():
    estado = {"api": "ok", "hora": datetime.now().isoformat(timespec="seconds")}
    try:
        banco().um("SELECT 1")
        estado["banco"] = "ok"
    except Exception as ex:  # noqa: BLE001 - a saúde nunca quebra
        estado["banco"] = f"erro: {ex}"
    try:
        m = inf().modelo()
        estado["modelo"] = f"{m.info.get('tipo')} k={m.info.get('k')} (α={m.info.get('alfa')}, τ={m.info.get('tau')})"
    except Exception as ex:  # noqa: BLE001
        estado["modelo"] = f"indisponível: {ex}"
    return estado


@app.post("/compatibilidade")
def compatibilidade(par: Par):
    try:
        return inf().compatibilidade(par.usuario_a, par.usuario_b, par.instante)
    except ValueError as ex:
        raise HTTPException(422, str(ex))
    except SemPerfil as ex:
        raise HTTPException(404, str(ex))
    except ModeloIndisponivel as ex:
        raise HTTPException(503, str(ex))


@app.get("/encontros/recentes")
def encontros_recentes(limite: int = Query(50, ge=1, le=500)):
    cols = ["encontro_id", "pulseira_id", "usuario_a", "usuario_b", "inicio", "local", "compatibilidade", "nivel",
            "generos", "latencia_ms", "enviado", "criado_em"]
    linhas = banco().todos(f"SELECT {', '.join(cols)} FROM inferencias ORDER BY criado_em DESC, inicio DESC "
                           f"LIMIT {int(limite)}")
    saida = []
    for linha in linhas:
        r = {k: (str(v) if isinstance(v, datetime) else v) for k, v in zip(cols, linha)}
        base = {"encontro_id": r["encontro_id"], "inicio": r["inicio"], "local": r["local"],
                "pulseira_id": r["pulseira_id"], "criado_em": r["criado_em"], "feedback_enviado": bool(r["enviado"])}
        try:
            saida.append(base | inf().compatibilidade(r["usuario_a"], r["usuario_b"], r["inicio"]))
        except (SemPerfil, ValueError, ModeloIndisponivel):
            saida.append(base | {"usuario_a": r["usuario_a"], "usuario_b": r["usuario_b"],
                                 "compatibilidade": r["compatibilidade"], "nivel": NIVEL_API.get(r["nivel"], "nada"),
                                 "generos_conexao": [g for g in (r["generos"] or "").split("|") if g]})
    return saida


@app.get("/usuarios/{usuario_id}")
def usuario(usuario_id: str):
    modelo = _modelo()
    try:
        p = inf().perfil(usuario_id)
    except SemPerfil as ex:
        raise HTTPException(404, str(ex))
    pert = modelo.agrupador.pertenca(p[GENEROS].to_numpy(dtype=float)[None, :])[0]
    nomes = modelo.nomes_tribos()
    a = inf().dados()["avaliacoes"]
    d = _demografia()
    demo = d.loc[usuario_id] if d is not None and usuario_id in d.index else None
    return {"usuario_id": usuario_id, "pulseira_id": inf().pulseira_de(usuario_id),
            "perfil": {g: round(float(v), 4) for g, v in p.items()},
            "tribo": inf().tribo(modelo, p),
            "pertenca": [{"id": t, "nome": nomes[t], "pertenca": round(float(v), 4)} for t, v in enumerate(pert)],
            "n_notas": int((a.usuario_id == usuario_id).sum()),
            "idade": None if demo is None else int(demo.idade), "sexo": None if demo is None else demo.sexo}


@app.get("/tribos")
def tribos():
    modelo = _modelo()
    p, t = _tribos_de_todos()
    nomes, d = modelo.nomes_tribos(), _demografia()
    saida = []
    for i, centro in enumerate(modelo.agrupador.centros_):
        membros = p.index[t == i]
        item = {"id": i, "nome": nomes[i], "cor": CORES[i % len(CORES)], "tamanho": int(len(membros)),
                "pct": round(100 * len(membros) / len(p), 2),
                "generos_principais": [GENEROS[j] for j in np.argsort(-centro)[:3]],
                "perfil_medio": {g: round(float(v), 4) for g, v in zip(GENEROS, centro)}}
        if d is not None:
            dm = d.reindex(membros)
            item["idade_media"] = None if dm.idade.isna().all() else round(float(dm.idade.mean()), 1)
            item["pct_sexo"] = {k: round(float(v) * 100, 1) for k, v in dm.sexo.value_counts(normalize=True).items()}
        saida.append(item)
    return saida


@app.get("/mapa")
def mapa(amostra: int = Query(2000, ge=10, le=10000)):
    from sklearn.decomposition import PCA

    modelo = _modelo()
    p, t = _tribos_de_todos()
    X = p[GENEROS].to_numpy()
    pca = PCA(2, random_state=7).fit(X)
    idx = np.sort(np.random.default_rng(7).choice(len(p), size=min(amostra, len(p)), replace=False))
    xy = pca.transform(X[idx])
    pert = modelo.agrupador.pertenca(X[idx])
    centros = pca.transform(modelo.agrupador.centros_)
    return {"variancia_explicada": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "pontos": [{"usuario": p.index[i], "x": round(float(a), 4), "y": round(float(b), 4), "tribo": int(t[i]),
                        "pertenca": round(float(pert[j, t[i]]), 4)} for j, (i, (a, b)) in enumerate(zip(idx, xy))],
            "centros": [{"tribo": i, "x": round(float(a), 4), "y": round(float(b), 4)}
                        for i, (a, b) in enumerate(centros)]}


@app.get("/modelo")
def modelo_info():
    r = ler_resultados()
    try:
        m = inf().modelo()
        r["servido"] = {**m.info, "cortes": m.cortes, "tribos": m.nomes_tribos()}
    except ModeloIndisponivel as ex:
        r["servido"] = {"erro": str(ex)}
    if not r or set(r) == {"servido"}:
        raise HTTPException(503, "Sem resultados: rode os experimentos e o treino de produção (ou a DAG).")
    return r


@app.get("/dados/resumo")
def dados_resumo():
    f = inf().dados()
    with _lock:
        if _cache.get("resumo_chave") != id(f):
            _cache["resumo"] = _resumo(f, inf().perfis())
            _cache["resumo_chave"] = id(f)
    return _cache["resumo"]


def _histograma(por_usuario: pd.Series) -> list[dict]:
    n, bordas = np.histogram(por_usuario, bins=[20, 50, 100, 200, 400, 800, max(3000, int(por_usuario.max()) + 1)])
    return [{"de": int(a), "ate": int(b), "usuarios": int(c)} for c, a, b in zip(n, bordas[:-1], bordas[1:])]


def _resumo(f: dict, perfis: pd.DataFrame) -> dict:
    a, o = f["avaliacoes"], f["obras"]
    por_usuario = a.groupby("usuario_id").size()
    g = o.assign(genero=o.generos.str.split("|")).explode("genero")
    notas_genero = a.merge(g[["obra_id", "genero"]], on="obra_id").genero.value_counts()
    out = {"usuarios": int(f["usuarios"].usuario_id.nunique()), "filmes": int(len(o)), "notas": int(len(a)),
           "generos": int(g.genero.nunique()), "usuarios_com_perfil": int(len(perfis)),
           "periodo_notas": [str(a.criado_em.min()), str(a.criado_em.max())],
           "distribuicao_notas": {int(k): int(v) for k, v in a.nota.value_counts().sort_index().items()},
           "notas_por_usuario": {"minimo": int(por_usuario.min()), "mediana": float(por_usuario.median()),
                                 "maximo": int(por_usuario.max()),
                                 "histograma": _histograma(por_usuario)},
           "notas_por_genero": {k: int(v) for k, v in notas_genero.items()},
           "filmes_por_genero": {k: int(v) for k, v in g.genero.value_counts().items()},
           "correlacao_generos": perfis[GENEROS].corr().round(3).fillna(0).to_dict()}
    d = _demografia()
    if d is not None:
        out["idade"] = {int(k): int(v) for k, v in d.idade.value_counts().sort_index().items()}
        out["sexo"] = {k: int(v) for k, v in d.sexo.value_counts().items()}
    return out


@app.get("/indicadores")
def indicadores():
    return calcular_indicadores(banco())
