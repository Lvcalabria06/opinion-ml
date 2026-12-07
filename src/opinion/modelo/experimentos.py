"""
Experimentos do agrupamento, registrados no MLflow e resumidos em data/processed/resultados_modelo.json.

  baseline   K-means para k = 2…15: WCSS (cotovelo), silhueta, Davies-Bouldin e Calinski-Harabasz, no
             treino e na validação; escolhe o k pela maior silhueta na validação com tribo mínima de 3%.
  comparar   K-means x hierárquico (Ward) x GMM, cada um no seu melhor k, + estabilidade (ARI em 5 folds).
  otimizar   Optuna (TPE) por modelo: k (e ligação no hierárquico, covariância no GMM); objetivo = silhueta
             na validação, descartando soluções com tribo menor que 3%; mede a estabilidade do melhor.

    python -m opinion.modelo.experimentos baseline|comparar|otimizar
"""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opinion.fontes.movielens import GENEROS  # noqa: E402
from opinion.modelo import PASTA_PROCESSADOS, atualizar_resultados, config, configurar_mlflow  # noqa: E402
from opinion.modelo.agrupamento import TIPOS, Agrupador  # noqa: E402
from opinion.modelo.metricas import estabilidade, internas  # noqa: E402


def dados(pasta=PASTA_PROCESSADOS) -> tuple[np.ndarray, np.ndarray]:
    p = pd.read_parquet(pasta / "perfis.parquet")
    return p.loc[p.split == "treino", GENEROS].to_numpy(), p.loc[p.split == "validacao", GENEROS].to_numpy()


def avaliar(X_tr, X_va, tipo: str, k: int, cfg: dict, **params) -> dict:
    inicio = perf_counter()
    ag = Agrupador(tipo, k, tau=cfg["tau_padrao"], semente=cfg["semente"], **params).fit(X_tr)
    tempo_s = perf_counter() - inicio
    tr = internas(X_tr, ag, cfg["silhueta_amostra"], cfg["semente"])
    va = internas(X_va, ag, cfg["silhueta_amostra"], cfg["semente"])
    return {"k": k, "tempo_treino_s": tempo_s, **{f"{n}_treino": v for n, v in tr.items()}, **{f"{n}_validacao": v for n, v in va.items()}}


def escolher_k(linhas: list[dict], menor_tribo: float) -> dict:
    validas = [r for r in linhas if r["menor_tribo_treino"] >= menor_tribo] or linhas
    return max(validas, key=lambda r: r["silhueta_validacao"])


def varrer_k(X_tr, X_va, tipo: str, cfg: dict, **params) -> list[dict]:
    return [avaliar(X_tr, X_va, tipo, k, cfg, **params) for k in range(cfg["k"]["min"], cfg["k"]["max"] + 1)]


def _figura_k(linhas: list[dict], titulo: str):
    t = pd.DataFrame(linhas)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(t.k, t.wcss_treino, "o-")
    ax[0].set(title="Cotovelo (WCSS, treino)", xlabel="k")
    ax[1].plot(t.k, t.silhueta_treino, "o-", label="treino")
    ax[1].plot(t.k, t.silhueta_validacao, "s--", label="validação")
    ax[1].set(title="Silhueta", xlabel="k")
    ax[1].legend()
    ax[2].plot(t.k, t.davies_bouldin_validacao, "o-")
    ax[2].set(title="Davies-Bouldin (validação, menor é melhor)", xlabel="k")
    fig.suptitle(titulo)
    fig.tight_layout()
    return fig


def baseline(cfg: dict) -> dict:
    mlflow = configurar_mlflow(cfg)
    X_tr, X_va = dados()
    mlflow.set_experiment(cfg["mlflow"]["experimentos"]["baseline"])
    with mlflow.start_run(run_name="kmeans_k2a15"):
        linhas = varrer_k(X_tr, X_va, "kmeans", cfg)
        for r in linhas:
            mlflow.log_metrics({n: v for n, v in r.items() if n != "k"}, step=r["k"])
        melhor = escolher_k(linhas, cfg["menor_tribo"])
        mlflow.log_params({"tipo": "kmeans", "k_escolhido": melhor["k"], "usuarios_treino": len(X_tr),
                           "usuarios_validacao": len(X_va)})
        mlflow.log_metrics({f"escolhido_{n}": v for n, v in melhor.items() if n != "k"})
        fig = _figura_k(linhas, "K-means (baseline)")
        mlflow.log_figure(fig, "cotovelo_silhueta.png")
        plt.close(fig)
    r = {"tipo": "kmeans", "por_k": linhas, "k_escolhido": melhor["k"], "escolhido": melhor,
         "decisao_k": "Maior silhueta na validação entre os valores de k com tribos de tamanho suficiente no treino."}
    atualizar_resultados("baseline", r)
    print(f"Baseline K-means: k = {melhor['k']}, silhueta validação = {melhor['silhueta_validacao']:.3f}")
    return r


def comparar(cfg: dict) -> dict:
    mlflow = configurar_mlflow(cfg)
    X_tr, X_va = dados()
    mlflow.set_experiment(cfg["mlflow"]["experimentos"]["comparacao"])
    resultado = {}
    for tipo in TIPOS:
        with mlflow.start_run(run_name=tipo):
            linhas = varrer_k(X_tr, X_va, tipo, cfg)
            melhor = escolher_k(linhas, cfg["menor_tribo"])
            aris = estabilidade(X_tr, tipo, {"k": melhor["k"]}, cfg["estabilidade"]["folds"], cfg["semente"])
            mlflow.log_params({"tipo": tipo, "k": melhor["k"]})
            mlflow.log_metrics({**{n: v for n, v in melhor.items() if n != "k"},
                                "estabilidade_ari_media": float(np.mean(aris)),
                                "estabilidade_ari_desvio": float(np.std(aris))})
            fig = _figura_k(linhas, tipo)
            mlflow.log_figure(fig, f"{tipo}_por_k.png")
            plt.close(fig)
            resultado[tipo] = {"tipo": tipo, "k": melhor["k"], "metricas": melhor, "estabilidade": aris, "por_k": linhas}
            print(f"{tipo:<12} k = {melhor['k']:>2}  silhueta val = {melhor['silhueta_validacao']:.3f}  "
                  f"ARI = {np.mean(aris):.3f} ± {np.std(aris):.3f}")
    atualizar_resultados("comparacao", resultado)
    return resultado


def _espaco(trial, tipo: str, cfg: dict) -> dict:
    p = {"k": trial.suggest_int("k", cfg["k"]["min"], cfg["k"]["max"])}
    if tipo == "hierarquico":
        p["linkage"] = trial.suggest_categorical("linkage", ["ward", "average", "complete"])
    if tipo == "gmm":
        p["covariance_type"] = trial.suggest_categorical("covariance_type", ["diag", "spherical", "full"])
    return p


def otimizar(cfg: dict) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mlflow = configurar_mlflow(cfg)
    X_tr, X_va = dados()
    mlflow.set_experiment(cfg["mlflow"]["experimentos"]["otimizacao"])
    resultado = {}
    for tipo in TIPOS:
        historico = []

        def objetivo(trial):
            p = _espaco(trial, tipo, cfg)
            r = avaliar(X_tr, X_va, tipo, p["k"], cfg, **{n: v for n, v in p.items() if n != "k"})
            historico.append({**p, "silhueta_validacao": r["silhueta_validacao"], "menor_tribo": r["menor_tribo_treino"]})
            return r["silhueta_validacao"] if r["menor_tribo_treino"] >= cfg["menor_tribo"] else -1.0

        estudo = optuna.create_study(direction="maximize",
                                     sampler=optuna.samplers.TPESampler(seed=cfg["optuna"]["semente"]))
        with mlflow.start_run(run_name=f"optuna_{tipo}"):
            estudo.optimize(objetivo, n_trials=cfg["optuna"]["n_trials"])
            for i, h in enumerate(historico):
                mlflow.log_metric("silhueta_validacao", h["silhueta_validacao"], step=i)
            mlflow.log_params({"tipo": tipo, "n_trials": cfg["optuna"]["n_trials"],
                               **{f"melhor_{n}": v for n, v in estudo.best_params.items()}})
            mlflow.log_metric("melhor_silhueta_validacao", estudo.best_value)
            mlflow.log_metric("estabilidade_ari_media", float(np.mean(estabilidade(
                X_tr, tipo, estudo.best_params, cfg["estabilidade"]["folds"], cfg["semente"]))))
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.plot([h["silhueta_validacao"] for h in historico], "o", alpha=0.6, label="tentativa")
            ax.plot(np.maximum.accumulate([max(h["silhueta_validacao"], -1) for h in historico]), "-", label="melhor até aqui")
            ax.set(title=f"Optuna (TPE) — {tipo}", xlabel="tentativa", ylabel="silhueta (validação)")
            ax.legend()
            mlflow.log_figure(fig, f"optuna_{tipo}.png")
            plt.close(fig)
        aris = estabilidade(X_tr, tipo, estudo.best_params, cfg["estabilidade"]["folds"], cfg["semente"])
        resultado[tipo] = {"tipo": tipo, "params": estudo.best_params, "silhueta_validacao": estudo.best_value,
                           "estabilidade": aris, "historico": historico}
        print(f"{tipo:<12} melhor {estudo.best_params}  silhueta val = {estudo.best_value:.3f}  "
              f"ARI = {np.mean(aris):.3f}")
    atualizar_resultados("otimizacao", resultado)
    return resultado


def main():
    ap = argparse.ArgumentParser(description="Experimentos do agrupamento (MLflow)")
    ap.add_argument("etapa", choices=["baseline", "comparar", "otimizar", "tudo"])
    a = ap.parse_args()
    cfg = config()
    etapas = ["baseline", "comparar", "otimizar"] if a.etapa == "tudo" else [a.etapa]
    for e in etapas:
        {"baseline": baseline, "comparar": comparar, "otimizar": otimizar}[e](cfg)
    print(json.dumps({"resultados": str(PASTA_PROCESSADOS / "resultados_modelo.json")}))


if __name__ == "__main__":
    main()
