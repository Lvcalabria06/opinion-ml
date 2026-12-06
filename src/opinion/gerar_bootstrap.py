"""
Gera o bootstrap do OpiniOn a partir do MovieLens 1M já convertido (data/reais/movielens/).

  historico_app/  usuarios.csv (com a pulseira de cada um), obras.csv, avaliacoes.csv — o "banco do app"
  pulseira/       encontros.csv e status.csv — o que a pulseira virtual publica no MQTT (replay)

Os encontros são sorteados ao acaso entre os usuários (premissas em config/simulacao.yaml); nas
mensagens, cada pessoa aparece pelo token rotativo do dia (contrato.token_do_dia), como na pulseira real.

    python -m opinion.gerar_bootstrap [--pular-se-existir]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from opinion import contrato as C
from opinion.fontes import PASTA_REAIS
from opinion.mundo import PASTA_BOOTSTRAP, carregar_config, sortear_encontro


def gerar(cfg: dict, reais: Path, saida: Path) -> dict:
    reais, saida = Path(reais), Path(saida)
    if not (reais / "avaliacoes.csv").is_file():
        raise FileNotFoundError(f"{reais}/avaliacoes.csv não existe. Rode antes: python -m opinion.fontes.movielens")
    rng = np.random.default_rng(cfg["semente"])
    app, pulseira = saida / "historico_app", saida / "pulseira"
    app.mkdir(parents=True, exist_ok=True)
    pulseira.mkdir(parents=True, exist_ok=True)

    notas = pd.read_csv(reais / "avaliacoes.csv", usecols=["usuario_id", "criado_em"])
    primeira = notas.groupby("usuario_id").criado_em.min().str[:10]
    u = pd.read_csv(reais / "usuarios.csv", usecols=["usuario_id"])
    u["pulseira_id"] = "pl-" + u.usuario_id.str.removeprefix("usr-")
    u["data_cadastro"] = u.usuario_id.map(primeira)
    u.to_csv(app / "usuarios.csv", index=False)
    for f in ("obras.csv", "avaliacoes.csv"):
        shutil.copyfile(reais / f, app / f)

    inicio = pd.Timestamp(cfg["inicio"])
    ids, pls = u.usuario_id.to_numpy(), u.pulseira_id.to_numpy()
    de, ate = cfg["horario"]["de"] * 3600, cfg["horario"]["ate"] * 3600
    linhas = []
    for dia in range(cfg["semanas"] * 7):
        data = inicio + pd.Timedelta(days=dia)
        segundos = np.sort(rng.integers(de, ate, size=cfg["encontros_por_dia"]))
        for s in segundos:
            a, b, local, dur, rssi = sortear_encontro(rng, len(u), cfg)
            quando = data + pd.Timedelta(seconds=int(s))
            linhas.append((f"e-{len(linhas) + 1:06d}", pls[a], C.token_do_dia(ids[a], quando.date()),
                           C.token_do_dia(ids[b], quando.date()), quando.isoformat(), dur, rssi, local))
    enc = pd.DataFrame(linhas, columns=["encontro_id", "pulseira_id", "usuario_a", "usuario_b", "inicio",
                                        "duracao_s", "rssi_medio", "local"])
    enc.to_csv(pulseira / "encontros.csv", index=False)

    # cada pulseira anuncia o modo no primeiro minuto da simulação
    discreto = rng.random(len(u)) < cfg["fracao_discreto"]
    ts = (inicio - pd.Timedelta(minutes=1)).isoformat()
    status = pd.DataFrame({"pulseira_id": pls,
                           "usuario": [C.token_do_dia(i, (inicio - pd.Timedelta(minutes=1)).date()) for i in ids],
                           "modo": np.where(discreto, "discreto", "aberto"), "ts": ts})
    status.to_csv(pulseira / "status.csv", index=False)
    return {"usuarios": len(u), "encontros": len(enc), "status": len(status)}


def main():
    ap = argparse.ArgumentParser(description="Gera data/bootstrap/ a partir do MovieLens convertido")
    ap.add_argument("--pular-se-existir", action="store_true", help="não regera se encontros.csv já existe")
    a = ap.parse_args()
    if a.pular_se_existir and (PASTA_BOOTSTRAP / "pulseira" / "encontros.csv").is_file():
        print("Bootstrap já existe; nada a fazer.")
        return
    print(gerar(carregar_config(), PASTA_REAIS / "movielens", PASTA_BOOTSTRAP))


if __name__ == "__main__":
    main()
