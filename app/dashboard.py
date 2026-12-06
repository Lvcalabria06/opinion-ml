"""
Dashboard PROVISÓRIO do OpiniOn (uma página). O dashboard definitivo, com as 5 telas, é feito por outra
equipe a partir da especificação do dashboard; este só mostra que a API responde.

    streamlit run app/dashboard.py        # OPINION_API_URL (padrão http://localhost:8000)

Mostra: estado da solução (/saude), compatibilidade de um par escolhido (POST /compatibilidade), os
últimos encontros calculados pelo consumidor MQTT (/encontros/recentes) e as métricas do modelo (/modelo):
escolha do k, comparação dos 3 modelos, otimização e validação; e o mapa das tribos (/mapa, /tribos). Nenhum cálculo de modelo é feito aqui.
"""
from __future__ import annotations

import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API = os.getenv("OPINION_API_URL", "http://localhost:8000")
ESTADO = {"nada": "⚪ nada", "luz_suave": "🔵 luz suave", "vibra": "🟣 vibra"}

st.set_page_config(page_title="OpiniOn", page_icon="⌚", layout="wide")
st.title("OpiniOn — quão compatíveis são duas pessoas que se encontraram?")
st.caption("Painel provisório. Os resultados são calculados pelo modelo na API, o mesmo serviço que responde "
           "às pulseiras; esta tela só os exibe.")


def chamar(metodo: str, rota: str, **kw):
    try:
        r = httpx.request(metodo, f"{API}{rota}", timeout=30, **kw)
    except httpx.HTTPError as ex:
        return None, f"API fora do ar ({ex.__class__.__name__}). Suba com: docker compose up"
    if r.status_code != 200:
        return None, r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
    return r.json(), None


saude, erro = chamar("GET", "/saude")
if erro:
    st.error(erro)
    st.stop()
c1, c2, c3 = st.columns(3)
c1.metric("API", saude["api"])
c2.metric("Banco", saude["banco"])
c3.metric("Modelo", saude["modelo"] if len(saude["modelo"]) < 40 else "indisponível")
if saude["modelo"].startswith("indisponível"):
    st.info("O modelo ainda não foi treinado. No Docker, a DAG do Airflow treina sozinha alguns minutos depois de "
            "subir; fora dele: python -m opinion.modelo.experimentos tudo && python -m opinion.modelo.producao")

st.subheader("Aproximar duas pessoas")
a, b, botao = st.columns([2, 2, 1])
usuario_a = a.text_input("Pessoa A", "usr-0012")
usuario_b = b.text_input("Pessoa B", "usr-0345")
if botao.button("Aproximar", use_container_width=True):
    r, erro = chamar("POST", "/compatibilidade", json={"usuario_a": usuario_a, "usuario_b": usuario_b})
    if erro:
        st.warning(erro)
    else:
        e, m, d = st.columns(3)
        e.metric("Compatibilidade", f"{r['compatibilidade']}%")
        m.metric("Pulseiras", ESTADO[r["nivel"]])
        d.metric("Cortes", f"luz ≥ {r['cortes']['luz_suave']}% · vibra ≥ {r['cortes']['vibra']}%")
        generos = " e ".join(r["generos_conexao"][:2]) or "nenhum gênero"
        ta, tb = r["tribo_a"], r["tribo_b"]
        tribos_txt = (f"estão os dois na tribo **{ta['nome']}**" if ta["id"] == tb["id"] else
                      f"estão em tribos diferentes (**{ta['nome']}** e **{tb['nome']}**)")
        st.success(f"Vocês são mais compatíveis que {r['compatibilidade']}% dos pares. Vocês {tribos_txt}; "
                   f"os gêneros que mais pesam nos dois são {generos}.")
        st.write(f"Tribo de A: **{ta['nome']}** ({ta['pertenca']:.0%}) · "
                 f"Tribo de B: **{tb['nome']}** ({tb['pertenca']:.0%})")
        st.caption("Como sai a %: o modelo de agrupamento diz quanto cada pessoa pertence a cada uma das tribos; "
                   "a compatibilidade é o quanto essas pertenças se sobrepõem, comparada com pares sorteados. "
                   "Os gêneros só explicam em quê o par se parece.")
        perfis = pd.DataFrame({"A": r["perfil_a"], "B": r["perfil_b"]})
        st.bar_chart(perfis)
        st.caption("Perfil de gosto: fração de cada gênero entre os filmes que a pessoa curtiu.")

st.subheader("Últimos encontros da pulseira")
recentes, erro = chamar("GET", "/encontros/recentes", params={"limite": 30})
if erro:
    st.warning(erro)
elif not recentes:
    st.info("Nenhum encontro calculado ainda. Ligue a pulseira virtual: "
            "python -m embedded.pulseira_virtual ao-vivo (ou aguarde o serviço pulseira-ao-vivo no Docker).")
else:
    t = pd.DataFrame(recentes)
    t["nivel"] = t.nivel.map(ESTADO)
    t["generos"] = t.generos_conexao.map(lambda g: ", ".join(g[:3]))
    st.dataframe(t[["inicio", "local", "usuario_a", "usuario_b", "compatibilidade", "nivel", "generos"]],
                 use_container_width=True, hide_index=True)
if st.button("Atualizar"):
    st.rerun()

# ---------------------------------------------------------------- métricas do modelo (GET /modelo)
NOMES = {"kmeans": "K-means", "hierarquico": "Hierárquico", "gmm": "GMM"}
GLOSSARIO = """
| Métrica | O que mede | Melhor quando |
|---|---|---|
| **WCSS** | soma das distâncias de cada pessoa ao centro da sua tribo (quão "apertadas" estão as tribos) | menor, mas **sempre** cai quando k cresce; por isso se procura o "cotovelo" |
| **Silhueta** | de −1 a 1: cada pessoa está mais perto da própria tribo do que da vizinha? | maior (acima de 0,5 = tribos bem separadas; perto de 0 = bordas difusas) |
| **Davies-Bouldin** | quanto as tribos se confundem umas com as outras | menor |
| **Calinski-Harabasz** | separação entre tribos ÷ espalhamento dentro delas | maior |
| **Menor tribo** | % das pessoas na menor tribo | ≥ 3% (tribos menores são ruído) |
| **Estabilidade (ARI)** | refazendo o modelo em 5 partes dos dados, as mesmas pessoas caem nas mesmas tribos? (1 = idêntico, 0 = acaso) | maior; a produção exige média ≥ 0,8 |
| **Spearman (gosto futuro)** | a compatibilidade calculada com as notas antigas acompanha a concordância nas notas futuras do par? | maior (0 = nenhuma relação) |
"""

st.divider()
st.header("Mapa das tribos")
mapa, erro_mapa = chamar("GET", "/mapa", params={"amostra": 2000})
tribos, erro_tribos = chamar("GET", "/tribos")
if erro_mapa or erro_tribos:
    st.warning(erro_mapa or erro_tribos)
else:
    nome = {t["id"]: f"{t['nome']} ({t['pct']:.0f}%)" for t in tribos}
    ordem = [nome[t["id"]] for t in tribos]
    cores = [t["cor"] for t in tribos]
    pts = pd.DataFrame(mapa["pontos"]).assign(tribo=lambda d: d.tribo.map(nome))
    cen = pd.DataFrame(mapa["centros"]).assign(tribo=lambda d: d.tribo.map(nome))
    escala = alt.Scale(domain=ordem, range=cores)
    pontos = alt.Chart(pts).mark_circle(size=22, opacity=0.55).encode(
        x=alt.X("x", title="eixo 1 do gosto"), y=alt.Y("y", title="eixo 2 do gosto"),
        color=alt.Color("tribo", scale=escala, title="Tribo", legend=alt.Legend(labelLimit=320, orient="bottom")),
        tooltip=["usuario", "tribo", alt.Tooltip("pertenca", format=".0%", title="pertença")])
    centros = alt.Chart(cen).mark_point(shape="cross", size=700, filled=True, color="#ffd400", stroke="black",
                                         strokeWidth=1.5, opacity=1).encode(
        x="x", y="y", tooltip=["tribo"])
    st.altair_chart((pontos + centros).properties(height=480), use_container_width=True)
    v = sum(mapa["variancia_explicada"]) * 100
    st.caption(f"Cada ponto é uma pessoa (amostra de {len(pts)}), colorida pela sua tribo; as cruzes são os centros "
               f"das tribos. Os 18 gêneros foram resumidos em 2 eixos (PCA), que guardam {v:.0f}% da variação dos "
               "perfis. Passe o mouse para ver a pessoa e a pertença.")
    st.info("Leitura: as três tribos ocupam regiões diferentes do mapa, mas as bordas se misturam: o gosto é um "
            "contínuo, não caixinhas (silhueta ≈ 0,23). Quem fica na borda entre duas tribos é uma \"ponte\": "
            "combina com as duas. Por isso a compatibilidade usa o perfil inteiro, e não só a tribo.")

st.divider()
st.header("Como o modelo foi escolhido")
info, erro = chamar("GET", "/modelo")
if erro:
    st.warning(erro)
    st.stop()
with st.expander("O que significa cada métrica", expanded=False):
    st.markdown(GLOSSARIO)

aba_k, aba_comp, aba_opt, aba_val = st.tabs(
    ["1. Escolha do k", "2. Comparação dos 3 modelos", "3. Otimização (Optuna)", "4. Validação"])

with aba_k:
    b = pd.DataFrame(info["baseline"]["por_k"]).set_index("k")
    st.caption(f"K-means com k de 2 a 15, medido nos usuários de validação. k escolhido: **{info['baseline']['k_escolhido']}**.")
    c1, c2 = st.columns(2)
    c1.markdown("**WCSS** (menor = tribos mais apertadas)")
    c1.line_chart(b["wcss_validacao"])
    c2.markdown("**Silhueta** (maior = tribos mais separadas)")
    c2.line_chart(b["silhueta_validacao"])
    c3, c4 = st.columns(2)
    c3.markdown("**Davies-Bouldin** (menor = melhor)")
    c3.line_chart(b["davies_bouldin_validacao"])
    c4.markdown("**Menor tribo** (% dos usuários; mínimo 3%)")
    c4.line_chart(b["menor_tribo_validacao"] * 100)
    st.info("Leitura: o WCSS cai sempre e não tem cotovelo nítido, então quem decide é a silhueta, máxima em k = 3. "
            "A partir de k = 5 aparece uma tribo com ~2% das pessoas, abaixo do mínimo de 3%.")

with aba_comp:
    linhas = []
    for tipo, d in info["comparacao"].items():
        m, ari = d["metricas"], d["estabilidade"]
        linhas.append({"Modelo": NOMES.get(tipo, tipo), "k": d["k"], "WCSS": m["wcss_validacao"],
                       "Silhueta": m["silhueta_validacao"], "Davies-Bouldin": m["davies_bouldin_validacao"],
                       "Calinski-Harabasz": m["calinski_harabasz_validacao"],
                       "Menor tribo (%)": m["menor_tribo_validacao"] * 100,
                       "Estabilidade (ARI médio)": sum(ari) / len(ari)})
    t = pd.DataFrame(linhas).set_index("Modelo")
    st.caption("Cada modelo no seu melhor k, medido nos usuários de validação.")
    st.dataframe(t.style.format({"WCSS": "{:.1f}", "Silhueta": "{:.3f}", "Davies-Bouldin": "{:.2f}",
                                 "Calinski-Harabasz": "{:.0f}", "Menor tribo (%)": "{:.0f}",
                                 "Estabilidade (ARI médio)": "{:.2f}"})
                 .highlight_max(subset=["Silhueta", "Calinski-Harabasz", "Estabilidade (ARI médio)"], color="#cde8d4")
                 .highlight_min(subset=["Davies-Bouldin"], color="#cde8d4"),
                 use_container_width=True)
    g1, g2 = st.columns(2)
    g1.markdown("**Silhueta**")
    g1.bar_chart(t["Silhueta"])
    g2.markdown("**Estabilidade (ARI médio)**")
    g2.bar_chart(t["Estabilidade (ARI médio)"])
    st.info("Leitura: os três empatam na silhueta (~0,21 a 0,23), mas só o K-means reencontra as mesmas tribos "
            "quando os dados mudam (ARI 0,97). O hierárquico (0,58) e o GMM (0,75) mudam as pessoas de tribo.")

with aba_opt:
    linhas = []
    for tipo, d in info["otimizacao"].items():
        ari = d["estabilidade"]
        media = sum(ari) / len(ari)
        linhas.append({"Modelo": NOMES.get(tipo, tipo),
                       "Melhores parâmetros": ", ".join(f"{k}={v}" for k, v in d["params"].items()),
                       "Silhueta": d["silhueta_validacao"], "Estabilidade (ARI médio)": media,
                       "Passa na regra (ARI ≥ 0,8)?": "sim" if media >= 0.8 else "não"})
    st.caption("40 tentativas do Optuna por modelo, maximizando a silhueta na validação.")
    st.dataframe(pd.DataFrame(linhas).set_index("Modelo").style.format(
        {"Silhueta": "{:.3f}", "Estabilidade (ARI médio)": "{:.2f}"}), use_container_width=True)
    hist = pd.DataFrame({NOMES.get(t_, t_): pd.Series([h["silhueta_validacao"] if h["menor_tribo"] >= 0.03 else None
                                                       for h in d["historico"]])
                         for t_, d in info["otimizacao"].items()})
    hist.index = hist.index + 1
    st.markdown("**Silhueta de cada tentativa** (falhas no traço = tentativas descartadas por terem uma tribo "
                "menor que 3% das pessoas)")
    st.line_chart(hist)
    st.info("Leitura: o melhor hierárquico chega à maior silhueta (0,285), mas é instável (ARI 0,53). A regra de "
            "produção é a maior silhueta entre os modelos estáveis: só o K-means com k = 3 passa.")

with aba_val:
    pr = info["producao"]
    tr, te = pr["treino"], pr["teste"]
    v = info["comparacao"].get(pr["tipo"], {}).get("metricas", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Silhueta no treino", f"{tr['silhueta']:.3f}")
    c2.metric("Silhueta na validação", f"{v.get('silhueta_validacao', float('nan')):.3f}")
    c3.metric("Silhueta no teste", f"{te['silhueta']:.3f}")
    st.caption("Valores parecidos nos três = sem superajuste: as tribos valem também para pessoas que o modelo "
               "nunca viu.")
    st.markdown("#### Verificação complementar: o gosto futuro")
    st.caption("Agrupamento não tem resposta certa, por isso o modelo é avaliado pelas métricas acima. Esta "
               "verificação extra só olha a utilidade para o produto: com as notas antigas de cada pessoa, "
               "calculamos a compatibilidade do par e vemos se, depois, o par deu notas parecidas aos mesmos "
               "filmes (concordância 1 = mesma nota; 0 = uma deu 1 e a outra 5).")
    d1, d2 = st.columns(2)
    d1.metric("Relação compatibilidade × concordância (validação)", f"{pr['spearman_validacao']:.3f}", help=f"Correlação de Spearman: 0 = nenhuma relação, 1 = total. {pr['pares_validacao']} pares.")
    d2.metric("Relação compatibilidade × concordância (teste)", f"{te['spearman']:.3f}", help=f"Correlação de Spearman: 0 = nenhuma relação, 1 = total. {te['pares']} pares.")
    rot = {"nenhum": "sem sinal", "periferico_leve": "luz suave", "periferico_perceptivel": "vibra"}
    niv = pd.DataFrame([{"Sinal": rot.get(n, n), "Pares": x["pares"], "Concordância futura": x["concordancia"]}
                        for n, x in te["por_nivel"].items()]).set_index("Sinal")
    st.markdown("**Concordância nas notas futuras, por sinal da pulseira (teste)**")
    st.dataframe(niv, use_container_width=True)
    st.markdown("**Concordância futura dos pares sinalizados em cada corte (validação)**")
    st.line_chart(pd.DataFrame(pr["curva_cortes"]).set_index("corte")["concordancia"])
    pn = te["por_nivel"]
    curva = {c["corte"]: c["concordancia"] for c in pr["curva_cortes"]}
    if (pn.get("nenhum", {}).get("concordancia") is not None
            and pn.get("periferico_perceptivel", {}).get("concordancia") is not None
            and 0 in curva and 90 in curva):
        def pontos(d):  # diferença de concordância convertida em pontos da escala de 1 a 5
            return f"{'+' if d >= 0 else '−'}{abs(d) * 4:.2f}".replace(".", ",")
        d_te = pn["periferico_perceptivel"]["concordancia"] - pn["nenhum"]["concordancia"]
        d_va = curva[90] - curva[0]
        mesmo_sentido = (d_te >= 0) == (d_va >= 0)
        st.info(f"Leitura: os pares que a pulseira faz vibrar dão, depois, notas {pontos(d_te)} ponto parecidas "
                f"no teste (contra os pares sem sinal) e {pontos(d_va)} ponto na validação (contra todos os pares), "
                "na escala de 1 a 5. "
                + ("As duas diferenças vão no mesmo sentido, mas são pequenas. " if mesmo_sentido else
                   "As duas diferenças têm sinais opostos e são muito pequenas: não há relação consistente. ")
                + "Estar na mesma tribo de gosto (gêneros) diz pouco sobre a nota exata que cada pessoa dará a um "
                "filme específico; duas fãs de ficção científica podem dar 5 e 3 ao mesmo filme. Isso não avalia "
                "o agrupamento, só a utilidade para o produto. Os cortes 70/90 são decisão de produto.")
    st.caption(f"Modelo servido: {pr['tipo']} k={pr['k']}, τ={pr['tau']}, α={pr['alfa']}. "
               "Todos os experimentos estão no MLflow: http://localhost:5000")
