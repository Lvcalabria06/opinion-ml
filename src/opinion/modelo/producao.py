"""
Modelo de produção (CC3 a CC6): o agrupamento escolhido na otimização + régua + cortes.

A compatibilidade sai do modelo (D-020): é a sobreposição das pertenças das duas pessoas às tribos
(α = 1, τ = 0,02 em config/modelo.yaml → compatibilidade); os gêneros só explicam "em quê".

  1. ajusta o agrupador escolhido (experimentos otimizar) nos usuários de TREINO, com o τ da config;
  2. calcula a verificação complementar do gosto futuro na VALIDAÇÃO (só relatada, não escolhe nada);
  3. ajusta a régua (percentis) com pares sorteados do treino;
  4. confere os cortes 70/90 na validação (curva da concordância futura por corte);
  5. mede o TESTE uma vez e registra opinion-agrupamento@producao no MLflow.

    python -m opinion.modelo.producao                  # treina e registra
    python -m opinion.modelo.producao --sem-registro   # só grava data/processed/modelo_producao.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_samples

from opinion.fontes.movielens import GENEROS, GENEROS_PT
from opinion.modelo import PASTA_PROCESSADOS, atualizar_resultados, config, configurar_mlflow, ler_resultados
from opinion.modelo.agrupamento import Agrupador
from opinion.modelo.compatibilidade import Regua, caminhos, nivel, nota_bruta, sobreposicao
from opinion.modelo.metricas import componentes, internas, pares_futuros

ARQUIVO = "modelo_producao.pkl"


class ModeloIndisponivel(RuntimeError):
    """Nenhum modelo de produção treinado (rode a DAG ou python -m opinion.modelo.producao)."""


class ModeloCompatibilidade:
    def __init__(self, agrupador: Agrupador, regua: Regua, alfa: float, cortes: dict, info: dict | None = None):
        self.agrupador, self.regua, self.alfa, self.cortes = agrupador, regua, float(alfa), dict(cortes)
        self.generos = list(GENEROS)
        self.info = info or {}

    def _vetor(self, perfil: pd.Series) -> np.ndarray:
        return perfil.reindex(self.generos).fillna(0).to_numpy(dtype=float)[None, :]

    def nomes_tribos(self) -> list[str]:
        """Nome de cada tribo pelos dois gêneros que mais a distinguem da média das tribos (ex.: "Ação & Ficção
        científica"). Drama e Comédia pesam em todas; o nome destaca o que é próprio de cada uma."""
        centros = self.agrupador.centros_
        media = centros.mean(axis=0)
        nomes = []
        for c in centros:
            top = [GENEROS_PT[self.generos[i]] for i in np.argsort(-(c - media))[:3]]
            nome = f"{top[0]} & {top[1]}"
            nomes.append(nome if nome not in nomes else f"{nome} & {top[2]}")
        return nomes

    def tribo(self, perfil: pd.Series) -> int:
        return int(self.agrupador.tribos(self._vetor(perfil))[0])

    def comparar(self, perfil_a: pd.Series, perfil_b: pd.Series) -> dict:
        va, vb = self._vetor(perfil_a), self._vetor(perfil_b)
        s = sobreposicao(self.agrupador.pertenca(va)[0], self.agrupador.pertenca(vb)[0])
        cos, conexoes = caminhos(pd.Series(va[0], index=self.generos), pd.Series(vb[0], index=self.generos))
        bruta = nota_bruta(s, cos, self.alfa)
        pct = self.regua.percentil(bruta)
        return {"compatibilidade": pct, "nivel": nivel(pct, self.cortes),
                "generos_conexao": [c["genero"] for c in conexoes], "caminhos": conexoes,
                "tribo_a": int(self.agrupador.tribos(va)[0]), "tribo_b": int(self.agrupador.tribos(vb)[0]),
                "sobreposicao": round(s, 4), "similaridade": round(cos, 4), "nota_bruta": round(bruta, 4),
                "cortes": self.cortes}


class ModeloInstavel(RuntimeError):
    """Nenhum candidato da otimização atingiu o ARI médio mínimo: o treino para sem promover nada."""


def _melhor_params(cfg: dict) -> dict:
    """Maior silhueta na validação entre os modelos otimizados que são estáveis (ARI médio >= ari_minimo).

    Se nenhum for estável, levanta ModeloInstavel antes de gravar ou registrar qualquer coisa: um modelo
    abaixo do mínimo nunca é promovido. Não há volta automática para um modelo anterior.
    """
    otim = ler_resultados().get("otimizacao", {})
    validos = [v for v in otim.values() if isinstance(v, dict) and "params" in v]
    if not validos:
        raise ModeloIndisponivel("Sem resultado da otimização: rode python -m opinion.modelo.experimentos otimizar")
    minimo = cfg["estabilidade"]["ari_minimo"]
    ari = {id(v): float(np.mean(v.get("estabilidade") or [0])) for v in validos}
    estaveis = [v for v in validos if ari[id(v)] >= minimo]
    if not estaveis:
        resumo = ", ".join(f"{v['tipo']} {ari[id(v)]:.3f}" for v in validos)
        raise ModeloInstavel(f"Nenhum candidato atingiu ARI médio >= {minimo} ({resumo}). Nenhum modelo foi "
                             "gravado nem registrado. Revise a otimização antes de treinar a produção.")
    melhor = max(estaveis, key=lambda v: v["silhueta_validacao"])
    return {"tipo": melhor["tipo"], **melhor["params"]}


def _concordancia_por_faixa(pct: np.ndarray, conc: np.ndarray, cortes: dict) -> dict:
    faixas = {"nenhum": pct < cortes["periferico_leve"],
              "periferico_leve": (pct >= cortes["periferico_leve"]) & (pct < cortes["periferico_perceptivel"]),
              "periferico_perceptivel": pct >= cortes["periferico_perceptivel"]}
    return {n: {"pares": int(m.sum()), "concordancia": round(float(conc[m].mean()), 4) if m.any() else None}
            for n, m in faixas.items()}


def treinar_producao(registrar: bool = True, perfis: pd.DataFrame | None = None, avaliacoes: pd.DataFrame | None = None,
                     obras: pd.DataFrame | None = None, params: dict | None = None, saida: Path = PASTA_PROCESSADOS,
                     cfg: dict | None = None) -> dict:
    cfg = cfg or config()
    saida = Path(saida)
    if perfis is None:
        perfis = pd.read_parquet(saida / "perfis.parquet")
    if avaliacoes is None or obras is None:
        from opinion.pipeline.ingestao import ler_staging
        f = ler_staging()
        avaliacoes, obras = f["avaliacoes"], f["obras"]
    params = dict(params or _melhor_params(cfg))
    tipo, k = params.pop("tipo"), params.pop("k")
    gf, sem = cfg["gosto_futuro"], cfg["semente"]

    X = perfis.drop(columns="split")[GENEROS]
    X_tr = X[perfis.split == "treino"].to_numpy()
    comp = cfg["compatibilidade"]
    alfa = float(comp["alfa"])
    ag = Agrupador(tipo, k, tau=float(comp["tau"]), semente=sem, **params).fit(X_tr)

    # 2. verificação complementar (gosto futuro): só relatada; τ e α são decisão de projeto (D-020)
    def futuro(split):
        usuarios = perfis.index[perfis.split == split].tolist()
        pp, pares = pares_futuros(avaliacoes, obras, usuarios, gf["fracao_passado"], gf["n_pares"], gf["min_comuns"], sem)
        return pp.loc[pares.usuario_a].to_numpy(), pp.loc[pares.usuario_b].to_numpy(), pares.concordancia.to_numpy()

    Pa, Pb, conc_va = futuro("validacao")

    # 3. régua com pares sorteados do treino
    rng = np.random.default_rng(sem)
    ia, ib = rng.integers(0, len(X_tr), (2, cfg["regua"]["n_pares"]))
    ia, ib = ia[ia != ib], ib[ia != ib]
    s, c = componentes(X_tr[ia], X_tr[ib], ag)
    regua = Regua().ajustar(alfa * s + (1 - alfa) * c)

    def percentis(Pa, Pb):
        s, c = componentes(Pa, Pb, ag)
        return np.clip(np.searchsorted(regua.quantis_, alfa * s + (1 - alfa) * c, side="right") - 1, 0, 100)

    # 4. cortes: concordância média dos pares sinalizados a partir de cada corte
    cortes = dict(cfg["cortes"])
    pct_va = percentis(Pa, Pb)
    rho_va = spearmanr(pct_va, conc_va).statistic if len(conc_va) > 2 else np.nan
    curva = [{"corte": int(c), "pct_sinalizados": round(float((pct_va >= c).mean() * 100), 2),
              "concordancia": round(float(conc_va[pct_va >= c].mean()), 4) if (pct_va >= c).any() else None}
             for c in range(0, 100, 10)]
    em = {p["corte"]: p["concordancia"] for p in curva}
    sobe = all(em.get(c) is not None for c in (0, 70, 90)) and em[0] < em[70] < em[90]
    decisao = ("mantidos 70/90: a concordância sobe a cada corte" if sobe else
               "mantidos 70/90 por decisão de produto, mas a concordância NÃO sobe a cada corte (ver curva)")

    # 5. teste, medido uma vez
    X_te = X[perfis.split == "teste"].to_numpy()
    Ta, Tb, conc_te = futuro("teste")
    pct_te = percentis(Ta, Tb)
    rho_te = spearmanr(pct_te, conc_te).statistic if len(conc_te) > 2 else np.nan
    teste = {**internas(X_te, ag, cfg["silhueta_amostra"], sem), "spearman": float(np.nan_to_num(rho_te, nan=0.0)),
             "pares": int(len(conc_te)), "concordancia_media": round(float(conc_te.mean()), 4) if len(conc_te) else None,
             "por_nivel": _concordancia_por_faixa(pct_te, conc_te, cortes)}

    tamanhos = np.bincount(ag.tribos(X_tr), minlength=ag.k)
    modelo = ModeloCompatibilidade(ag, regua, alfa, cortes, info={"tipo": tipo, "k": k, "tau": ag.tau, "alfa": alfa})
    modelo.info["treinado_em"] = datetime.now().isoformat(timespec="seconds")
    X_va = X[perfis.split == "validacao"].to_numpy()
    rotulos_va = ag.tribos(X_va)
    silhueta_usuarios = []
    if 1 < len(np.unique(rotulos_va)) < len(X_va):
        valores = silhouette_samples(X_va, rotulos_va)
        silhueta_usuarios = [{"tribo": int(t), "silhueta": sorted(np.round(valores[rotulos_va == t], 4).tolist())}
                             for t in np.unique(rotulos_va)]
    nomes = modelo.nomes_tribos()
    tribos = [{"tribo": t, "nome": nomes[t], "usuarios_treino": int(tamanhos[t]),
               "generos_principais": [g for g, _ in sorted(zip(GENEROS, ag.centros_[t]), key=lambda x: -x[1])[:3]],
               "centro": {g: round(float(v), 4) for g, v in zip(GENEROS, ag.centros_[t])}} for t in range(ag.k)]
    resumo = {"tipo": tipo, "k": k, "params": params, "tau": ag.tau, "alfa": alfa, "cortes": cortes,
              "spearman_validacao": float(np.nan_to_num(rho_va, nan=0.0)), "pares_validacao": int(len(conc_va)),
              "curva_cortes": curva, "decisao_cortes": decisao, "treino": internas(X_tr, ag, cfg["silhueta_amostra"], sem),
              "teste": teste, "tribos": tribos, "treinado_em": modelo.info["treinado_em"],
              "silhueta_por_tribo": silhueta_usuarios,
              "validacao": internas(X_va, ag, cfg["silhueta_amostra"], sem)}

    saida.mkdir(parents=True, exist_ok=True)
    (saida / ARQUIVO).write_bytes(pickle.dumps(modelo))
    if registrar:
        resumo["registro"] = _registrar(modelo, resumo, cfg)
    atualizar_resultados("producao", resumo, saida / "resultados_modelo.json")
    return resumo


def _registrar(modelo: ModeloCompatibilidade, r: dict, cfg: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mlflow.tracking import MlflowClient

    mlflow = configurar_mlflow(cfg)
    m = cfg["mlflow"]
    mlflow.set_experiment(m["experimentos"]["otimizacao"])
    with mlflow.start_run(run_name="producao") as run, tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params({"tipo": r["tipo"], "k": r["k"], "tau": r["tau"], "alfa": r["alfa"], **r["params"],
                           **{f"corte_{n}": v for n, v in r["cortes"].items()}})
        mlflow.log_metrics({"spearman_validacao": r["spearman_validacao"],
                            **{f"treino_{n}": v for n, v in r["treino"].items()},
                            **{f"teste_{n}": v for n, v in r["teste"].items() if isinstance(v, (int, float))}})
        fig, ax = plt.subplots(figsize=(6, 4))
        cv = [p for p in r["curva_cortes"] if p["concordancia"] is not None]
        ax.plot([p["pct_sinalizados"] for p in cv], [p["concordancia"] for p in cv], "o-")
        for p in cv:
            ax.annotate(str(p["corte"]), (p["pct_sinalizados"], p["concordancia"]), fontsize=8)
        ax.set(xlabel="% de encontros sinalizados", ylabel="concordância futura média",
               title="Cortes de compatibilidade (validação)")
        mlflow.log_figure(fig, "curva_cortes.png")
        plt.close(fig)
        mlflow.log_dict(r, "resumo_producao.json")
        caminho = Path(tmp) / ARQUIVO
        caminho.write_bytes(pickle.dumps(modelo))
        info = mlflow.pyfunc.log_model(name="modelo", python_model=_Pyfunc(), artifacts={"modelo": str(caminho)},
                                       registered_model_name=m["modelo_registrado"])
    versao = info.registered_model_version
    MlflowClient().set_registered_model_alias(m["modelo_registrado"], m["alias"], versao)
    return {"run_id": run.info.run_id, "modelo": m["modelo_registrado"], "versao": int(versao), "alias": m["alias"]}


try:
    import mlflow.pyfunc as _pf

    class _Pyfunc(_pf.PythonModel):
        """Entrada: DataFrame com colunas a_<gênero> e b_<gênero>; saída: compatibilidade (0–100)."""

        def load_context(self, context):
            self.modelo = pickle.loads(Path(context.artifacts["modelo"]).read_bytes())

        def predict(self, context, model_input: pd.DataFrame, params=None) -> list[int]:
            ga = [f"a_{g}" for g in GENEROS]
            gb = [f"b_{g}" for g in GENEROS]
            return [self.modelo.comparar(pd.Series(r[ga].to_numpy(), index=GENEROS),
                                         pd.Series(r[gb].to_numpy(), index=GENEROS))["compatibilidade"]
                    for _, r in model_input.iterrows()]
except ImportError:  # pragma: no cover - mlflow é dependência do projeto
    _Pyfunc = None


def carregar(pasta: Path = PASTA_PROCESSADOS, usar_mlflow: bool = True) -> ModeloCompatibilidade:
    """Modelo @producao do MLflow; se o MLflow não responder, a cópia local em data/processed/."""
    if usar_mlflow:
        try:
            mlflow = configurar_mlflow()
            m = config()["mlflow"]
            return mlflow.pyfunc.load_model(f"models:/{m['modelo_registrado']}@{m['alias']}").unwrap_python_model().modelo
        except Exception:  # noqa: BLE001 - qualquer falha do MLflow cai na cópia local
            pass
    arquivo = Path(pasta) / ARQUIVO
    if not arquivo.is_file():
        raise ModeloIndisponivel(f"Nenhum modelo em {arquivo} nem no MLflow. Rode: python -m opinion.modelo.producao")
    return pickle.loads(arquivo.read_bytes())


def main():
    ap = argparse.ArgumentParser(description="Treina e registra o modelo de produção (agrupamento)")
    ap.add_argument("--sem-registro", action="store_true", help="não registra no MLflow")
    a = ap.parse_args()
    # pelo módulo importado (não __main__), para o pickle guardar opinion.modelo.producao.ModeloCompatibilidade
    from opinion.modelo import producao
    r = producao.treinar_producao(registrar=not a.sem_registro)
    print(json.dumps({k: r[k] for k in ("tipo", "k", "tau", "alfa", "spearman_validacao", "decisao_cortes")},
                     ensure_ascii=False, indent=2))
    print("Teste:", json.dumps(r["teste"], ensure_ascii=False))
    if "registro" in r:
        print("Registrado:", r["registro"])


if __name__ == "__main__":
    main()
