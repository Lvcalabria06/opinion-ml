import pandas as pd
import plotly.express as px
import streamlit as st

from painel import AIRFLOW_URL, ATUALIZACAO, NIVEIS, grafico, obter

st.title("A solução está funcionando agora?")


@st.fragment(run_every=ATUALIZACAO)
def monitorar():
    with st.spinner("Consultando operação…"):
        dados = obter("/indicadores")
        saude = obter("/saude")
    if saude:
        for coluna, (campo, rotulo) in zip(st.columns(5), (
                ("api", "API"), ("mqtt", "Broker MQTT"), ("banco", "Banco"),
                ("ingestao", "Ingestão"), ("inferencia", "Inferência"))):
            estado = saude.get(campo, {})
            if isinstance(estado, dict):
                texto = estado.get("estado", "não verificado")
                detalhe = f"Última atividade: {estado['ultima_atividade']}" if estado.get("ultima_atividade") else None
            else:
                texto, detalhe = estado, None
            icone = "🟢" if texto in {"ok", "atividade recente"} else "🔴" if texto.startswith("erro") else "⚪"
            coluna.markdown(f"**{rotulo}**")
            coluna.caption(f"{icone} {texto}")
            if detalhe:
                coluna.caption(detalhe)
        treino = saude.get("airflow") or {}
        resultado = treino.get("estado", "não verificado")
        icone = {"success": "🟢", "failed": "🔴"}.get(resultado, "⚪")
        rotulo = {"success": "sucesso", "failed": "falha"}.get(resultado, resultado)
        st.write(f"**Último treino no Airflow** · {icone} {rotulo}"
                 + (f" · {treino['data']}" if treino.get("data") else ""))
    st.markdown(f"[Execuções da DAG no Airflow]({AIRFLOW_URL}/dags/opinion_pipeline)")
    if not dados:
        return
    st.caption(f"Atualização a cada {ATUALIZACAO} s · Última leitura {dados['calculado_em']}")
    comp, lat = dados["compatibilidade_media"], dados["latencia_media_ms"]
    for coluna, (rotulo, valor) in zip(st.columns(4), (
            ("Encontros registrados", dados["encontros_total"]), ("Inferências", dados["inferencias_total"]),
            ("Compatibilidade média", f"{comp:g}%" if comp is not None else "—"),
            ("Latência média da inferência", f"{lat:g} ms" if lat is not None else "—"))):
        coluna.metric(rotulo, valor)
    st.subheader("Sinais das pulseiras")
    for coluna, (nivel, nome) in zip(st.columns(3), NIVEIS.items()):
        valor = f"{dados['pct_por_nivel'][nivel]:g}%" if dados["inferencias_total"] else "—"
        coluna.metric(nome, valor)
    st.caption("Percentuais sobre as inferências registradas.")
    st.subheader("Encontros por minuto")
    if dados["encontros_por_minuto"]:
        serie = pd.DataFrame(dados["encontros_por_minuto"])
        grafico(px.line(serie, x="minuto", y="encontros", markers=True,
                        labels={"minuto": "Horário da inferência", "encontros": "Encontros por minuto"}),
                "Cada ponto conta as inferências naquele minuto. Minutos sem eventos não aparecem na série.")
    else:
        st.info("Ainda não há inferências. Ligue a pulseira virtual para acompanhar os encontros.")
    st.subheader("Erros recentes")
    st.metric("Mensagens MQTT rejeitadas", dados["mensagens_invalidas"])
    if dados["erros_recentes"]:
        st.dataframe(dados["erros_recentes"], hide_index=True)
    else:
        st.caption("Nenhuma rejeição MQTT registrada.")
    st.caption("Falhas nas consultas à API aparecem nos avisos da tela.")


monitorar()
st.subheader("Métricas do Projeto 6")
st.info("Espaço reservado para os indicadores de produto a definir com Design.")
