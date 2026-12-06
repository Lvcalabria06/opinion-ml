"""
Funções de cada etapa do pipeline, no formato que a DAG do Airflow chama, e um executor de
linha de comando para rodar tudo sem Airflow.

    python -m opinion.pipeline.executar                    # fonte = banco (DATABASE_URL)
    python -m opinion.pipeline.executar --fonte arquivos   # direto do data/bootstrap
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import yaml

from opinion.pipeline import CONFIG_PIPELINE, PASTA_PROCESSADOS, PASTA_STAGING, ingestao
from opinion.pipeline.perfis import dividir_usuarios, perfil_generos


def config() -> dict:
    return yaml.safe_load(Path(CONFIG_PIPELINE).read_text(encoding="utf-8"))


def etapa_ingestao(staging=PASTA_STAGING, fonte="banco", pasta_bootstrap=None) -> dict:
    return ingestao.executar(Path(staging), fonte, pasta_bootstrap)


def etapa_perfis(staging=PASTA_STAGING, saida=PASTA_PROCESSADOS) -> dict:
    """Perfil de gosto com as notas anteriores ao primeiro encontro + split por usuário."""
    c = config()
    f = ingestao.ler_staging(staging)
    ate = f["encontros"].inicio.min()
    p = perfil_generos(f["avaliacoes"], f["obras"], ate=ate, nota_curtida=c["perfis"]["nota_curtida"])
    p["split"] = p.index.map(dividir_usuarios(list(p.index), tuple(c["split"]["fracoes"]), c["split"]["semente"]))
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    p.to_parquet(saida / "perfis.parquet")
    meta = {"usuarios": len(p), "sem_perfil": int(len(f["usuarios"]) - len(p)),
            "por_split": {k: int(v) for k, v in p.split.value_counts().items()},
            "notas_ate": str(ate), "nota_curtida": c["perfis"]["nota_curtida"],
            "gerado_em": datetime.now().isoformat(timespec="seconds")}
    (saida / "metadados.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def rodar_tudo(fonte="banco", staging=PASTA_STAGING, saida=PASTA_PROCESSADOS, pasta_bootstrap=None,
               verbose=True) -> dict:
    etapas = [("ingestao", lambda: etapa_ingestao(staging, fonte, pasta_bootstrap)),
              ("perfis", lambda: etapa_perfis(staging, saida))]
    resultado = {}
    for nome, fn in etapas:
        t = time.time()
        resultado[nome] = fn()
        if verbose:
            print(f"[{nome:<9}] {time.time() - t:5.1f} s  {resultado[nome]}")
    return resultado


def main():
    ap = argparse.ArgumentParser(description="Pipeline de dados do OpiniOn (sem Airflow)")
    ap.add_argument("--fonte", choices=["banco", "arquivos"], default="banco")
    ap.add_argument("--bootstrap", help="pasta do bootstrap (fonte=arquivos)")
    a = ap.parse_args()
    rodar_tudo(a.fonte, pasta_bootstrap=a.bootstrap)
    print(f"Arquivos em {PASTA_PROCESSADOS}")


if __name__ == "__main__":
    main()
