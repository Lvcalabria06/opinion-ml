"""
Pipeline de dados do OpiniOn (CC2, agrupamento).

Etapas (cada uma vira uma task da DAG do Airflow em dags/opinion_pipeline.py):

  1. ingestao   extrai do banco operacional (o que a ingestão MQTT gravou + histórico do app)
                para uma área de staging, com checagens de consistência
  2. perfis     perfil de gosto (proporção dos 18 gêneros) com as notas anteriores aos
                encontros e divisão treino/validação/teste por usuário

Para rodar sem Airflow:  python -m opinion.pipeline.executar
"""
import os
from pathlib import Path

from opinion.mundo import RAIZ

PASTA_DADOS = Path(os.getenv("OPINION_DATA_DIR", RAIZ / "data"))
PASTA_STAGING = PASTA_DADOS / "staging"
PASTA_PROCESSADOS = PASTA_DADOS / "processed"
CONFIG_PIPELINE = RAIZ / "config" / "pipeline.yaml"
