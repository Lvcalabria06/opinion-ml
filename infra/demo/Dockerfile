# Imagem do container app (e do mlflow) do deploy para apresentação (D-021).
# Igual ao Dockerfile da raiz, mais o broker MQTT e o supervisor de processos.
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends mosquitto supervisor \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY config ./config
COPY src ./src
COPY embedded ./embedded
COPY api ./api
COPY app ./app
COPY infra/mosquitto/mosquitto.conf /etc/mosquitto/opinion.conf
COPY infra/demo ./infra/demo
RUN chmod +x infra/demo/preparar.sh
# O container app roda com o UID do host (AIRFLOW_UID), que não existe no /etc/passwd da imagem:
# HOME=/tmp dá onde Streamlit e Matplotlib gravarem configuração; USER e LOGNAME evitam falhas de
# bibliotecas que perguntam o nome do usuário (getpass).
ENV PYTHONPATH=/app/src:/app \
    OPINION_HOME=/app \
    HOME=/tmp \
    USER=opinion \
    LOGNAME=opinion
