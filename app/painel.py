"""Componentes e cliente HTTP compartilhados entre as telas."""
import os

import httpx
import plotly.express as px
import streamlit as st

API = os.getenv("OPINION_API_URL", "http://localhost:8000").rstrip("/")
ATUALIZACAO = min(10, max(5, int(os.getenv("OPINION_DASHBOARD_ATUALIZACAO_S", "5"))))
MLFLOW_URL = os.getenv("OPINION_MLFLOW_PUBLIC_URL", "http://localhost:5000")
AIRFLOW_URL = os.getenv("OPINION_AIRFLOW_PUBLIC_URL", "http://localhost:8080")
NIVEIS = {"nada": "Sem sinal", "luz_suave": "Luz suave", "vibra": "Vibra"}
CORES_NIVEIS = {"nada": "#94a3b8", "luz_suave": "#38bdf8", "vibra": "#a855f7"}


def obter(rota, *, corpo=None, **params):
    try:
        resposta = httpx.request("GET" if corpo is None else "POST", f"{API}{rota}",
                                 params=params, json=corpo, timeout=8)
        if resposta.is_success:
            return resposta.json()
        detalhe = resposta.json().get("detail") if resposta.status_code < 500 else None
        st.warning(detalhe or f"{rota} indisponível no momento (HTTP {resposta.status_code}).")
    except httpx.RequestError:
        st.warning(f"Sem resposta da API ao consultar {rota}. Confira se o serviço está rodando.")
    except (ValueError, AttributeError):
        st.warning(f"A API devolveu uma resposta inválida para {rota}.")
    return None


@st.fragment(run_every=ATUALIZACAO)
def rodape_lateral():
    with st.container():
        st.divider()
        st.caption("Estado da solução")
        estado = obter("/saude")
        if estado:
            for campo, nome in (("api", "API"), ("banco", "Banco"), ("mqtt", "MQTT")):
                st.caption(f"{nome} · {estado.get(campo, 'não verificado')}")
            st.caption(f"Modelo · {estado.get('modelo', 'não verificado')}")
            if estado.get("versao_modelo") is not None:
                st.caption(f"Versão · {estado['versao_modelo']}")
            elif estado.get("treinado_em"):
                st.caption(f"Treinado em · {estado['treinado_em']}")


def grafico(figura, leitura, *, chave=None):
    figura.update_layout(margin=dict(l=12, r=12, t=16, b=12))
    st.plotly_chart(figura, key=chave, config={"displayModeBar": False})
    st.caption(leitura)


def barras(valores, eixo, unidade, leitura, *, chave=None, cor=None):
    if valores:
        grafico(px.bar(x=list(valores), y=list(valores.values()), color_discrete_sequence=[cor] if cor else None,
                       labels={"x": eixo, "y": unidade}), leitura, chave=chave)
    else:
        st.info(f"Sem dados de {eixo.lower()}.")
