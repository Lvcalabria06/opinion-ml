import pandas as pd
import plotly.express as px
import streamlit as st

from painel import MLFLOW_URL, barras, grafico, obter

NOMES = {"kmeans": "K-means", "hierarquico": "Hierárquico", "gmm": "GMM"}
SINAIS = {"nenhum": "Sem sinal", "periferico_leve": "Luz suave", "periferico_perceptivel": "Vibra"}
METRICAS = {
    "WCSS": "Soma das distâncias quadráticas dentro das tribos. Procure a desaceleração da queda.",
    "Silhueta": "Entre −1 e 1. Valores maiores indicam tribos mais separadas.",
    "Davies-Bouldin": "Valores menores indicam menos confusão entre tribos.",
    "Calinski-Harabasz": "Valores maiores indicam mais separação em relação ao espalhamento nas tribos.",
    "ARI": "Quanto os agrupamentos se repetem em amostras diferentes. 1 indica agrupamentos idênticos.",
}
st.title("O agrupamento é bom? Por que esse k? Por que esse corte?")
with st.spinner("Carregando os resultados do modelo…"):
    info = obter("/modelo")
if not info:
    st.info("Rode os experimentos e o treino de produção para ver as métricas.")
    st.stop()

baseline = info.get("baseline", {})
comparacao = info.get("comparacao", {})
otimizacao = info.get("otimizacao", {})
prod = info.get("producao", {})
servido = info.get("servido", {})

st.subheader("Escolha do k")
if baseline:
    b = pd.DataFrame(baseline["por_k"])
    escolhido = baseline["k_escolhido"]
    for coluna, (nome, campo) in zip(st.columns(3), (
            ("WCSS", "wcss_validacao"), ("Silhueta", "silhueta_validacao"),
            ("Davies-Bouldin", "davies_bouldin_validacao"))):
        with coluna:
            st.markdown(f"**{nome}**", help=METRICAS[nome])
            fig = px.line(b, x="k", y=campo, markers=True, labels={campo: nome})
            if nome == "Silhueta":
                melhor = b.loc[b[campo].idxmax()]
                fig.add_scatter(x=[melhor.k], y=[melhor[campo]], mode="markers", name="Máximo",
                                marker=dict(symbol="star", size=14))
            if nome == "WCSS" and baseline.get("k_cotovelo") is not None:
                fig.add_vline(x=baseline["k_cotovelo"], annotation_text="Cotovelo")
            leitura = {
                "WCSS": "Observe onde a queda desacelera. A rodada pode não ter um cotovelo nítido.",
                "Silhueta": "A estrela marca a maior silhueta medida na validação.",
                "Davies-Bouldin": "Valores menores indicam menos sobreposição entre as tribos.",
            }
            grafico(fig, leitura[nome])
    st.info(f"k escolhido = {escolhido}. {baseline.get('decisao_k', 'A seleção usa a silhueta na validação.')}")
else:
    st.info("Baseline ainda indisponível.")

st.subheader("Comparação dos modelos")
if comparacao:
    linhas = []
    for tipo, d in comparacao.items():
        m, ari = d["metricas"], d["estabilidade"]
        linhas.append({"Modelo": NOMES.get(tipo, tipo), "Produção": "✓" if tipo == prod.get("tipo") else "",
                       "k": d["k"], "WCSS": m["wcss_validacao"], "Silhueta": m["silhueta_validacao"],
                       "Davies-Bouldin": m["davies_bouldin_validacao"],
                       "Calinski-Harabasz": m["calinski_harabasz_validacao"],
                       "Menor tribo (%)": 100 * m["menor_tribo_validacao"],
                       "ARI médio": sum(ari) / len(ari) if ari else None,
                       "Treino (s)": m.get("tempo_treino_s")})
    tabela = pd.DataFrame(linhas)
    st.dataframe(tabela, hide_index=True)
    st.caption("O ✓ indica o tipo selecionado para produção. Os valores nesta tabela são da comparação antes do Optuna.")
    for coluna, metrica in zip(st.columns(4), ("Silhueta", "Davies-Bouldin", "Calinski-Harabasz", "ARI médio")):
        with coluna:
            st.markdown(f"**{metrica}**", help=METRICAS.get(metrica, METRICAS["ARI"]))
            barras(dict(zip(tabela["Modelo"], tabela[metrica])), "Modelo", metrica,
                   METRICAS.get(metrica, METRICAS["ARI"]))
else:
    st.info("Comparação ainda indisponível.")

st.subheader("Qualidade das tribos")
if prod.get("tribos"):
    cores = {t["id"]: t["cor"] for t in (obter("/tribos") or [])}
    nomes = {t["tribo"]: t["nome"] for t in prod["tribos"]}
    if prod.get("silhueta_por_tribo"):
        fig = px.area()
        deslocamento = 0
        for t in prod["silhueta_por_tribo"]:
            valores = t["silhueta"]
            usuarios = list(range(deslocamento, deslocamento + len(valores)))
            fig.add_scatter(x=valores, y=usuarios, mode="lines", fill="tozerox",
                            name=nomes[t["tribo"]], line=dict(color=cores.get(t["tribo"])))
            deslocamento += len(valores)
        fig.update_layout(xaxis_title="Silhueta individual", yaxis_title="Usuários ordenados por tribo")
        grafico(fig, "Cada faixa reúne a silhueta dos usuários de uma tribo na validação. Valores negativos indicam possíveis sobreposições.")
    else:
        st.info("A silhueta individual aparece após um novo treino de produção.")
    t = pd.DataFrame(prod["tribos"])
    grafico(px.bar(t, x="nome", y="usuarios_treino", color="nome",
                   color_discrete_map={nomes[i]: c for i, c in cores.items() if i in nomes},
                   labels={"nome": "Tribo", "usuarios_treino": "Usuários no treino"}),
            "As alturas mostram quantos usuários do treino pertencem a cada tribo.")

st.subheader("Estabilidade e validação")
aris = [{"Modelo": NOMES.get(tipo, tipo), "ARI": valor}
        for tipo, d in (otimizacao or comparacao).items() for valor in d["estabilidade"]]
if aris:
    grafico(px.box(pd.DataFrame(aris), x="Modelo", y="ARI", points="all"),
            "Valores altos e concentrados indicam agrupamentos que se repetem entre folds.")
if prod.get("teste"):
    v = prod.get("validacao", {}).get("silhueta")
    for coluna, (nome, valor) in zip(st.columns(3), (
            ("Treino", prod["treino"]["silhueta"]), ("Validação", v), ("Teste", prod["teste"]["silhueta"]))):
        coluna.metric(f"Silhueta · {nome}", f"{valor:.3f}" if valor is not None else "—", help=METRICAS["Silhueta"])
    st.caption("Uma queda expressiva fora do treino pode indicar superajuste. Valores baixos nos três conjuntos indicam separação limitada.")

st.subheader("Otimização")
if otimizacao:
    st.dataframe([{"Modelo": NOMES.get(tipo, tipo), "Melhores parâmetros": str(d["params"]),
                   "Silhueta na validação": d["silhueta_validacao"]} for tipo, d in otimizacao.items()],
                 hide_index=True)
    tentativas = [{"Modelo": NOMES.get(tipo, tipo), "Tentativa": i, "Silhueta": h["silhueta_validacao"]}
                  for tipo, d in otimizacao.items() for i, h in enumerate(d["historico"], 1)]
    if tentativas:
        grafico(px.line(pd.DataFrame(tentativas), x="Tentativa", y="Silhueta", color="Modelo"),
                "Cada ponto mostra a silhueta de uma tentativa do Optuna. A seleção para produção também exige estabilidade.")
st.markdown(f"[Experimentos no MLflow]({MLFLOW_URL})")

if prod.get("curva_cortes"):
    st.subheader("O corte da pulseira")
    curva = pd.DataFrame(prod["curva_cortes"]).dropna(subset=["concordancia"])
    base = curva.loc[curva["corte"] == 0, "concordancia"]
    if not base.empty:
        curva["Ganho (p.p.)"] = 100 * (curva["concordancia"] - base.iloc[0])
        curva["Marca"] = curva["corte"].map(lambda c: f"{c}%" if c in prod["cortes"].values() else "")
        fig = px.line(curva, x="pct_sinalizados", y="Ganho (p.p.)", markers=True, text="Marca", hover_data=["corte"],
                      labels={"pct_sinalizados": "Encontros sinalizados (%)"})
        fig.update_traces(textposition="top center")
        grafico(fig, "O ganho compara a concordância futura dos pares sinalizados com a de todos os pares da validação.")
    st.caption(prod["decisao_cortes"])

if prod.get("teste"):
    st.subheader("Verificação complementar do gosto futuro")
    teste = prod["teste"]
    st.caption("Esta checagem mede a utilidade do sinal para o produto, depois das métricas de agrupamento.")
    a, b = st.columns(2)
    a.metric("Spearman · validação", f"{prod['spearman_validacao']:.3f}", help="Perto de zero indica pouca relação monotônica.")
    b.metric("Spearman · teste", f"{teste['spearman']:.3f}", help="Perto de zero indica pouca relação monotônica.")
    barras({SINAIS[n]: d["concordancia"] for n, d in teste["por_nivel"].items() if d["concordancia"] is not None},
           "Sinal da pulseira (teste)", "Concordância nas notas futuras (0–1)",
           "Compare diferenças entre faixas e leia em conjunto com a correlação de Spearman.")

if servido.get("tipo"):
    versao = prod.get("registro", {}).get("versao", "local")
    st.caption(f"{NOMES.get(servido['tipo'], servido['tipo'])} · k={servido['k']} · versão {versao}"
               + (f" · treino {prod['treinado_em']}" if prod.get("treinado_em") else ""))
elif servido.get("erro"):
    st.warning(servido["erro"])
