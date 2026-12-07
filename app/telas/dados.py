import pandas as pd
import plotly.express as px
import streamlit as st

from painel import barras, grafico, obter

st.title("De onde vêm os dados e como foram tratados?")
with st.spinner("Carregando o resumo do MovieLens…"):
    dados = obter("/dados/resumo")
if not dados or not dados.get("notas"):
    st.info("Carregue o histórico do MovieLens 1M para ver a análise de dados.")
    st.stop()

for coluna, (campo, rotulo) in zip(st.columns(4), (
        ("usuarios", "Usuários"), ("filmes", "Filmes"), ("notas", "Notas"), ("generos", "Gêneros"))):
    coluna.metric(rotulo, f"{dados[campo]:,}".replace(",", "."))
inicio, fim = dados["periodo_notas"]
st.caption(f"Período das notas · {inicio[:10]} a {fim[:10]} · datas deslocadas para anteceder a simulação")

notas, atividade = st.columns(2)
with notas:
    st.subheader("Distribuição das notas")
    barras({str(n): dados["distribuicao_notas"].get(str(n), 0) for n in range(1, 6)}, "Nota", "Avaliações",
           "Compare as frequências da escala de 1 a 5 para ver quais notas são mais comuns.")
with atividade:
    st.subheader("Notas por usuário")
    hist = {f"{x['de']}–{x['ate'] - 1}": x["usuarios"] for x in dados["notas_por_usuario"]["histograma"]}
    barras(hist, "Avaliações por usuário", "Usuários",
           f"As barras agrupam usuários por volume de avaliações. Mínimo observado: {dados['notas_por_usuario']['minimo']}.")

st.subheader("Popularidade por gênero")
generos = {g: dados["notas_por_genero"].get(g, 0) for g in dados["correlacao_generos"]}
barras(dict(sorted(generos.items(), key=lambda item: -item[1])), "Gênero", "Avaliações",
       "Cada avaliação conta em todos os gêneros do filme, então as barras podem somar mais que o total de notas.")

idade, sexo = st.columns(2)
with idade:
    st.subheader("Faixas de idade")
    faixas = {"1": "Até 17", "18": "18–24", "25": "25–34", "35": "35–44",
              "45": "45–49", "50": "50–55", "56": "56 ou mais"}
    barras({faixas.get(i, i): n for i, n in dados.get("idade", {}).items()}, "Faixa etária", "Usuários",
           "O MovieLens registra a idade em faixas. As barras mostram quais faixas têm maior presença.")
with sexo:
    st.subheader("Sexo informado")
    barras(dados.get("sexo"), "Sexo", "Usuários",
           "As contagens descrevem a composição da base.")

st.subheader("Correlação entre gêneros")
corr = pd.DataFrame(dados["correlacao_generos"])
if not corr.empty:
    grafico(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu", aspect="auto",
                      labels={"x": "Gênero", "y": "Gênero", "color": "Correlação"}),
            "Correlação positiva indica gêneros que tendem a ter participação alta nos mesmos perfis.")

st.subheader("Tratamento dos dados")
st.markdown("""
- O MovieLens 1M inclui usuários com pelo menos 20 notas.
- O perfil prioriza notas a partir de 4 e usa notas a partir de 3 se não houver nenhuma nota 4 ou 5. Em cada encontro, só entram as notas anteriores ao início.
- Cada filme divide seu peso entre os gêneros para que filmes com várias classificações tenham o mesmo peso. As proporções somam 1 e permitem comparar pessoas com volumes diferentes de avaliações.
- Os modelos usam as frações na mesma escala, sem padronização por gênero. Idade e sexo descrevem a base.
""")
st.caption("Fonte e licença · MovieLens 1M (GroupLens). Harper & Konstan (2015), The MovieLens Datasets: History and Context.")
st.markdown("[Termos de uso do MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)")
