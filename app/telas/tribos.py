import pandas as pd
import plotly.express as px
import streamlit as st

from painel import barras, grafico, obter

st.title("Quais tribos de gosto existem e onde cada pessoa está?")
with st.spinner("Carregando tribos e mapa…"):
    tribos = obter("/tribos")
    mapa = obter("/mapa", amostra=10000)
if not tribos or not mapa or not mapa.get("pontos"):
    st.info("O mapa estará disponível após o treino de produção.")
    st.stop()

por_id = {t["id"]: t["nome"] for t in tribos}
cores = {t["nome"]: t["cor"] for t in tribos}
todos = pd.DataFrame(mapa["pontos"])
ids = todos["usuario"].sort_values().to_list()
par = [u for u in st.session_state.get("par", ()) if u in ids]
if st.session_state.get("par_mapa") != par:
    st.session_state["destaques"] = par
    st.session_state["par_mapa"] = par
a, b = st.columns(2)
destaques = a.multiselect("Buscar até dois usuários pelo ID", ids, max_selections=2, key="destaques")
filtro = b.multiselect("Filtrar por tribo", list(cores), placeholder="Todas as tribos")
todos["Tribo"] = todos["tribo"].map(por_id)
visiveis = todos[todos["Tribo"].isin(filtro)] if filtro else todos
pontos = pd.concat([visiveis, todos[todos["usuario"].isin(destaques)]]).drop_duplicates("usuario")
centros = pd.DataFrame(mapa["centros"])
centros["Tribo"] = centros["tribo"].map(por_id)
centros = centros[centros["Tribo"].isin(pontos["Tribo"])]
fig = px.scatter(pontos, x="x", y="y", color="Tribo", color_discrete_map=cores, opacity=.55,
                 hover_name="usuario", hover_data={"pertenca": ":.0%"},
                 labels={"x": "Eixo 1 do gosto", "y": "Eixo 2 do gosto", "pertenca": "Pertença"})
for _, centro in centros.iterrows():
    fig.add_scatter(x=[centro.x], y=[centro.y], mode="markers", name=f"Centro · {centro.Tribo}",
                    marker=dict(symbol="x", size=17, color=cores[centro.Tribo]), showlegend=False)
selecionados = pontos[pontos["usuario"].isin(destaques)]
if not selecionados.empty:
    fig.add_scatter(x=selecionados.x, y=selecionados.y, mode="lines+markers+text",
                    text=selecionados.usuario, textposition="top center", name="Usuários destacados",
                    marker=dict(symbol="circle-open", size=15), line=dict(dash="dot"))
grafico(fig, "Cada ponto é uma pessoa e cada × marca um centro. Quem fica na borda pode combinar com duas tribos.")

st.subheader("Perfis das tribos")
for t in tribos:
    if filtro and t["nome"] not in filtro:
        continue
    with st.container(border=True):
        st.subheader(t["nome"])
        st.caption(f"{t['tamanho']} usuários · {t['pct']:g}% · {', '.join(t['generos_principais'])}")
        idade = t.get("idade_media")
        sexo = " · ".join(f"{s} {p:g}%" for s, p in t.get("pct_sexo", {}).items())
        st.caption(f"Idade média aproximada: {idade:g} anos · {sexo}" if idade is not None else "Demografia indisponível.")
        barras({g: v * 100 for g, v in t["perfil_medio"].items()}, "Gênero", "Participação no perfil (%)",
               "As maiores barras mostram os gêneros mais presentes no perfil médio da tribo.",
               chave=f"tribo-{t['id']}", cor=t["cor"])
