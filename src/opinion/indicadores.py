"""
Indicadores de operação (tela "Operação" do dashboard), calculados do banco operacional.

  encontros_total        encontros gravados pela ingestão MQTT
  encontros_por_minuto   série das inferências por minuto (últimos 120 minutos com movimento)
  pct_por_nivel          % de encontros com nível nenhum / luz suave / vibra
  compatibilidade_media  média da compatibilidade calculada (0–100)
  latencia_media_ms      tempo médio de cálculo da inferência
  mensagens_invalidas    mensagens MQTT rejeitadas pela ingestão (e as últimas, com o motivo)

Usado pela API (/indicadores) e, por ela, pelo dashboard.
"""
from __future__ import annotations

import pandas as pd

from opinion.inferencia import NIVEL_API


def calcular(banco) -> dict:
    total = banco.um("SELECT COUNT(*) FROM encontros")[0]
    inf = pd.DataFrame(banco.todos("SELECT compatibilidade, nivel, latencia_ms, criado_em FROM inferencias"),
                       columns=["compatibilidade", "nivel", "latencia_ms", "criado_em"])
    invalidas = banco.um("SELECT COUNT(*) FROM mqtt_mensagens WHERE valida = 0")[0]
    erros = banco.todos("SELECT topico, erro, recebido_em FROM mqtt_mensagens WHERE valida = 0 "
                        "ORDER BY recebido_em DESC LIMIT 10")
    out = {"calculado_em": pd.Timestamp.now().isoformat(timespec="seconds"), "encontros_total": int(total),
           "inferencias_total": int(len(inf)), "mensagens_invalidas": int(invalidas),
           "erros_recentes": [{"topico": t, "erro": e, "recebido_em": str(r)} for t, e, r in erros]}
    if inf.empty:
        return out | {"encontros_por_minuto": [], "pct_por_nivel": {n: 0.0 for n in NIVEL_API.values()},
                      "compatibilidade_media": None, "latencia_media_ms": None}
    minuto = pd.to_datetime(inf.criado_em.astype(str), format="ISO8601").dt.floor("min")
    serie = minuto.value_counts().sort_index().tail(120)
    pct = inf.nivel.map(NIVEL_API).value_counts(normalize=True) * 100
    comp = pd.to_numeric(inf.compatibilidade, errors="coerce")
    lat = pd.to_numeric(inf.latencia_ms, errors="coerce")
    return out | {
        "encontros_por_minuto": [{"minuto": m.isoformat(), "encontros": int(n)} for m, n in serie.items()],
        "pct_por_nivel": {n: round(float(pct.get(n, 0.0)), 2) for n in NIVEL_API.values()},
        "compatibilidade_media": None if comp.isna().all() else round(float(comp.mean()), 2),
        "latencia_media_ms": None if lat.isna().all() else round(float(lat.mean()), 1),
    }
