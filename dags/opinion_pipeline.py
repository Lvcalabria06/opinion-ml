"""
DAG opinion_pipeline — pipeline de dados (CC2) e treino do modelo de produção (CC7/CC8)

    ingestao ── perfis ── experimentos ── treino_producao

ingestao         extrai do banco operacional (encontros recebidos via MQTT + histórico do app)
                 para data/staging/, com checagens de consistência
perfis           perfil de gosto (18 gêneros) com as notas anteriores aos encontros e o split por usuário
                 → data/processed/perfis.parquet
experimentos     baseline (K-means, k = 2…15), comparação (K-means x hierárquico x GMM + estabilidade) e
                 otimização (Optuna), registrados no MLflow → data/processed/resultados_modelo.json
treino_producao  escolhe τ, α, régua e cortes, mede o teste e registra opinion-agrupamento@producao.
                 A API e o consumidor MQTT passam a usar a nova versão sozinhos.
                 Desligue com OPINION_TREINAR_NA_DAG=0.

Roda todo dia. Para disparar na mão: botão "Trigger" na interface, ou  airflow dags test opinion_pipeline
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

# permite importar o pacote `opinion` (em src/) quando ele não está instalado nem no PYTHONPATH
RAIZ_PROJETO = Path(os.getenv("OPINION_HOME") or Path(__file__).resolve().parents[1])
if str(RAIZ_PROJETO / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO / "src"))

try:                                    # Airflow 3
    from airflow.sdk import dag, task
except ImportError:                     # Airflow 2.x
    from airflow.decorators import dag, task

FONTE = os.getenv("OPINION_FONTE", "banco")   # "banco" (padrão) ou "arquivos" (direto do bootstrap)


def _registrar_estado_treino(contexto):
    from opinion.pipeline import PASTA_PROCESSADOS

    tarefa = contexto["ti"]
    destino = PASTA_PROCESSADOS / "estado_treino_airflow.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    estado = str(getattr(tarefa.state, "value", tarefa.state))
    if estado == "success" and os.getenv("OPINION_TREINAR_NA_DAG", "1") == "0":
        estado = "treino desativado"
    dados = {"estado": estado, "data": (tarefa.end_date or datetime.now()).isoformat()}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destino.parent, delete=False) as arquivo:
        json.dump(dados, arquivo)
    Path(arquivo.name).chmod(0o644)
    Path(arquivo.name).replace(destino)


@dag(
    dag_id="opinion_pipeline",
    description="OpiniOn — encontros e notas -> perfis de gosto -> agrupamento -> modelo de produção",
    schedule="@daily",
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "cc-opinion", "retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["opinion", "cc2", "cc7", "agrupamento"],
)
def opinion_pipeline():

    @task
    def ingestao() -> dict:
        from opinion.pipeline.executar import etapa_ingestao
        r = etapa_ingestao(fonte=FONTE)
        print(f"Ingestão: {r['linhas']}")
        return {k: v for k, v in r.items() if k != "linhas"}

    @task
    def perfis(_: dict) -> dict:
        from opinion.pipeline.executar import etapa_perfis
        return etapa_perfis()

    @task
    def experimentos(_: dict) -> dict:
        from opinion.modelo import config
        from opinion.modelo.experimentos import baseline, comparar, otimizar
        cfg = config()
        b, _c, o = baseline(cfg), comparar(cfg), otimizar(cfg)
        return {"k_baseline": b["k_escolhido"],
                "otimizacao": {t: {"params": v["params"], "silhueta_validacao": round(v["silhueta_validacao"], 4)}
                               for t, v in o.items()}}

    @task(on_success_callback=_registrar_estado_treino, on_failure_callback=_registrar_estado_treino)
    def treino_producao(_: dict) -> dict:
        if os.getenv("OPINION_TREINAR_NA_DAG", "1") == "0":
            print("Treino desligado (OPINION_TREINAR_NA_DAG=0)")
            return {"registrado": False}
        from opinion.modelo.producao import treinar_producao
        r = treinar_producao()
        print(f"Produção: {r['tipo']} k={r['k']} τ={r['tau']} α={r['alfa']} | Spearman validação "
              f"{r['spearman_validacao']:.3f} | teste: silhueta {r['teste']['silhueta']:.3f}, "
              f"Spearman {r['teste']['spearman']:.3f} | {r.get('registro')}")
        return {"tipo": r["tipo"], "k": r["k"], "registro": r.get("registro")}

    treino_producao(experimentos(perfis(ingestao())))


opinion_pipeline()
