"""Dashboard OpiniOn. Execute com streamlit run app/dashboard.py."""
import streamlit as st

from painel import rodape_lateral

st.set_page_config(page_title="OpiniOn", page_icon="⌚", layout="wide")
st.sidebar.title("OpiniOn")
pagina = st.navigation([
    st.Page("telas/pulseiras.py", title="Pulseiras ao vivo", default=True),
    st.Page("telas/tribos.py", title="Mapa das tribos"),
    st.Page("telas/modelo.py", title="Modelo"),
    st.Page("telas/dados.py", title="Dados"),
    st.Page("telas/operacao.py", title="Operação"),
])
with st.sidebar:
    rodape_lateral()
pagina.run()
