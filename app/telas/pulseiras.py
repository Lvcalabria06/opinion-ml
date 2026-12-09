from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from painel import ATUALIZACAO, CORES_NIVEIS, NIVEIS, grafico, obter

st.title("O que acontece quando duas pessoas se encontram?")
modo = st.radio("Modo", ["Automático", "Manual"], horizontal=True)

ESTILO = """
<style>
.pulseira { width: 94px; margin: 0 auto 8px; padding: 17px 0; border-radius: 24px;
  background: #334155; border: 2px solid #475569; }
.visor { height: 54px; margin: 0 4px; border-radius: 16px; display: grid; place-items: center;
  background: #0f172a; border: 2px solid #64748b; }
.led { width: 19px; height: 19px; border-radius: 50%; background: var(--sinal); }
.luz_suave .led { animation: pulsar 2s ease-in-out 4; }
.vibra { animation: vibrar .16s ease-in-out 42; }
@keyframes pulsar { 50% { opacity: .35; box-shadow: 0 0 16px 8px var(--sinal); } }
@keyframes vibrar { 25% { transform: translateX(-3px) rotate(-3deg); }
  75% { transform: translateX(3px) rotate(3deg); } }
@media (prefers-reduced-motion: reduce) { .luz_suave .led, .vibra { animation: none; } }
</style>
"""


def pulseira(letra, usuario, nivel, animar):
    cor = CORES_NIVEIS[nivel]
    classe = nivel if animar else ""
    st.markdown(
        f'{ESTILO}<div style="text-align:center"><strong>Pulseira {letra}</strong>'
        f'<div class="pulseira {classe}" style="--sinal:{cor}" aria-hidden="true">'
        f'<div class="visor"><div class="led"></div></div></div>'
        f'{escape(usuario or "Aguardando")} · {NIVEIS[nivel]}</div>',
        unsafe_allow_html=True,
    )


def medidor(r):
    nota = r.get("compatibilidade")
    if nota is None:
        st.info("Ainda faltam notas para calcular a compatibilidade.")
        return
    cortes = r.get("cortes", {})
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=nota, number={"suffix": "%"},
        gauge={"shape": "bullet", "axis": {"range": [0, 100], "tickvals": sorted({0, 100, *cortes.values()})},
               "bar": {"color": CORES_NIVEIS[r["nivel"]]}, "bgcolor": "#e2e8f0",
               "steps": [{"range": [cortes[n], cortes.get("vibra", 100) if n == "luz_suave" else 100],
                          "color": CORES_NIVEIS[n], "thickness": .25} for n in cortes]},
    ))
    fig.update_layout(height=110, margin=dict(l=20, r=45, t=10, b=30))
    st.plotly_chart(fig, config={"displayModeBar": False})
    st.caption("Percentil entre pares. As marcas indicam os cortes de luz suave e vibração.")


def legenda(cortes):
    """O que cada cor da pulseira significa; os limites vêm dos cortes do modelo servido."""
    luz, vibra = cortes.get("luz_suave"), cortes.get("vibra")
    faixas = {
        "nada": f"abaixo do percentil {luz}" if luz is not None else "abaixo do corte de luz suave",
        "luz_suave": f"percentil {luz} a {vibra - 1}: gostos parecidos" if luz is not None and vibra is not None
                     else "gostos parecidos",
        "vibra": f"percentil {vibra} ou mais: muito compatíveis" if vibra is not None else "muito compatíveis",
    }
    itens = "".join(
        f'<span style="margin-right:18px;white-space:nowrap">'
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
        f'background:{CORES_NIVEIS[n]};margin-right:6px;vertical-align:middle"></span>'
        f'<strong>{NIVEIS[n]}</strong> · {escape(faixas[n])}</span>'
        for n in ("nada", "luz_suave", "vibra"))
    st.markdown(f'<div style="margin:4px 0 14px">{itens}</div>', unsafe_allow_html=True)


def caminhos(r):
    liga = r.get("caminhos", [])[:5]
    if not liga:
        st.info("Sem caminhos de gênero para este par.")
        return
    n = len(liga)
    rotulos = [r["usuario_a"], *(g["genero"] for g in liga), r["usuario_b"]]
    forcas = [g["forca"] for g in liga]
    fig = go.Figure(go.Sankey(arrangement="fixed",
        node=dict(label=rotulos, x=[.02, *([.5] * n), .98],
                  y=[.5, *((i + .5) / n for i in range(n)), .5], pad=12),
        link=dict(source=[0] * n + list(range(1, n + 1)),
                  target=list(range(1, n + 1)) + [n + 1] * n, value=forcas * 2)))
    fig.update_layout(height=335)
    grafico(fig, "Linhas mais espessas indicam gêneros com maior força de conexão.")


def exibir(r, animar=True):
    r = r or {}
    a, b = r.get("usuario_a"), r.get("usuario_b")
    nivel = r.get("nivel", "nada")
    legenda(r.get("cortes", {}))
    esquerda, meio, direita = st.columns([1, 2, 1])
    for letra, coluna, usuario in (("A", esquerda, a), ("B", direita, b)):
        with coluna:
            sinal = r.get("niveis_pulseiras", {}).get(letra.lower(), nivel)
            pulseira(letra, usuario, sinal, animar)
            tribo = r.get(f"tribo_{letra.lower()}")
            if tribo:
                cor = r.get("cores_tribos", {}).get(str(tribo["id"]), "#64748b")
                st.markdown(f'<span style="border-left:5px solid {cor};padding-left:6px">'
                            f'{escape(tribo["nome"])} · {tribo["pertenca"]:.0%}</span>', unsafe_allow_html=True)
    if not a or not b:
        return
    with meio:
        medidor(r)
    if r.get("compatibilidade") is not None:
        nota = r["compatibilidade"]
        generos = " e ".join(r.get("generos_conexao", [])[:2])
        st.success(f"Vocês são {nota}% compatíveis, mais que {nota}% dos pares."
                   + (f" Vocês se conectam por {generos}." if generos else ""))
    if r.get("perfil_a") and r.get("perfil_b"):
        esquerda, direita = st.columns(2)
        with esquerda:
            st.subheader("Perfis de gosto")
            perfis = pd.DataFrame({a: r["perfil_a"], b: r["perfil_b"]}).rename_axis("Gênero")
            fig = px.bar(perfis, barmode="group", labels={"value": "Fração do perfil", "variable": "Pessoa"})
            fig.update_yaxes(tickformat=".0%")
            grafico(fig, "Compare quanto cada gênero representa nos filmes curtidos de cada pessoa.")
        with direita:
            st.subheader("Gêneros que conectam")
            caminhos(r)


def manual():
    a, b = st.columns(2)
    usuario_a = a.text_input("Pessoa A", "usr-0012").strip()
    usuario_b = b.text_input("Pessoa B", "usr-0345").strip()
    aproximar, aleatorio, compativel = st.columns(3)
    pedido = None
    if aproximar.button("Aproximar"):
        pedido = ("/compatibilidade", {"usuario_a": usuario_a, "usuario_b": usuario_b}, {})
    if aleatorio.button("Par aleatório"):
        pedido = ("/compatibilidade/exemplo", None, {"tipo": "aleatorio"})
    if compativel.button("Par muito compatível"):
        pedido = ("/compatibilidade/exemplo", None, {"tipo": "compativel"})
    if pedido:
        rota, corpo, params = pedido
        with st.spinner("Consultando a compatibilidade…"):
            r = obter(rota, corpo=corpo, **params)
        st.session_state["manual"] = r
        if r:
            st.session_state["par"] = (r["usuario_a"], r["usuario_b"])
    if st.session_state.get("manual"):
        st.caption("Prévia do sinal para o par selecionado.")
    exibir(st.session_state.get("manual"), animar=bool(pedido))


@st.fragment(run_every=ATUALIZACAO)
def recentes(automatico):
    with st.spinner("Consultando os encontros da pulseira…"):
        registros = obter("/encontros/recentes", limite=30, detalhes=False)
        if automatico:
            exibir_automatico(registros)
    st.subheader("Últimos encontros")
    if registros:
        st.dataframe([{
            "Hora": r["inicio"], "Pessoa A": r["usuario_a"], "Pessoa B": r["usuario_b"],
            "Compatibilidade": f"{r['compatibilidade']}%" if r["compatibilidade"] is not None else "—",
            "Nível": NIVEIS[r["nivel"]], "Gêneros": ", ".join(r["generos_conexao"]),
        } for r in registros], hide_index=True)
    elif registros == []:
        st.info("Nenhum encontro calculado. Ligue a pulseira virtual ou aguarde o primeiro treino.")


def exibir_automatico(registros):
    if not registros:
        exibir(None)
        return
    atual = registros[0]
    eid = atual["encontro_id"]
    cache = st.session_state.get("automatico", {})
    novo = cache.get("encontro_id") != eid
    if novo:
        detalhe = obter(f"/encontros/{eid}")
        if detalhe:
            atual = detalhe
            st.session_state["automatico"] = atual
    else:
        atual = cache
    st.session_state["par"] = (atual["usuario_a"], atual["usuario_b"])
    st.caption(f"Encontro de {atual['inicio']} · consulta a cada {ATUALIZACAO} s")
    exibir(atual, animar=novo)


if modo == "Manual":
    manual()
recentes(modo == "Automático")
