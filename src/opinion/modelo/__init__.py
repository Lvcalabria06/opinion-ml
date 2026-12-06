"""
Modelo de agrupamento do OpiniOn (CC3 a CC6).

  agrupamento      K-means, hierárquico (Ward) e GMM com a mesma interface
  compatibilidade  sobreposição das tribos, caminhos usuário → gênero → usuário, régua e nível
  metricas         WCSS, silhueta, Davies-Bouldin, Calinski-Harabasz, estabilidade, gosto futuro
  experimentos     python -m opinion.modelo.experimentos baseline|comparar|otimizar   (MLflow)
  producao         python -m opinion.modelo.producao   (registra opinion-agrupamento@producao)
"""
import json
import os
from pathlib import Path

import yaml

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from opinion.mundo import RAIZ
from opinion.pipeline import PASTA_PROCESSADOS

CONFIG_MODELO = RAIZ / "config" / "modelo.yaml"
RESULTADOS = PASTA_PROCESSADOS / "resultados_modelo.json"


def config() -> dict:
    return yaml.safe_load(Path(CONFIG_MODELO).read_text(encoding="utf-8"))


def configurar_mlflow(cfg: dict | None = None):
    """Aponta o MLflow para MLFLOW_TRACKING_URI (Docker) ou para o sqlite de config/modelo.yaml."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    uri = os.getenv("MLFLOW_TRACKING_URI") or (cfg or config())["mlflow"]["tracking_uri"]
    if uri.startswith("sqlite:///") and not Path(uri.removeprefix("sqlite:///")).is_absolute():
        caminho = RAIZ / uri.removeprefix("sqlite:///")
        caminho.parent.mkdir(parents=True, exist_ok=True)
        uri = "sqlite:///" + caminho.as_posix()
    mlflow.set_tracking_uri(uri)
    return mlflow


def ler_resultados(arquivo: Path = RESULTADOS) -> dict:
    return json.loads(Path(arquivo).read_text(encoding="utf-8")) if Path(arquivo).is_file() else {}


def atualizar_resultados(secao: str, dados: dict, arquivo: Path = RESULTADOS) -> dict:
    """Grava uma seção (baseline, comparacao, otimizacao, producao) em resultados_modelo.json."""
    r = ler_resultados(arquivo)
    r[secao] = dados
    Path(arquivo).parent.mkdir(parents=True, exist_ok=True)
    Path(arquivo).write_text(json.dumps(r, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return r


__all__ = ["ler_resultados", "atualizar_resultados", "CONFIG_MODELO", "PASTA_PROCESSADOS", "RESULTADOS", "config", "configurar_mlflow"]
