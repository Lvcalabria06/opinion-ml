FROM apache/airflow:3.1.0-python3.12
# Só o que a DAG usa (pipeline de perfis, experimentos e treino de produção). Fixar o apache-airflow
# na mesma instalação impede que essas dependências troquem pacotes do Airflow (FastAPI, SQLAlchemy...).
# mlflow-skinny basta para registrar no servidor MLflow do compose. O scikit-learn tem a MESMA versão
# de requirements.txt: a API carrega o modelo que o Airflow treina.
RUN pip install --no-cache-dir "apache-airflow==3.1.0" "scikit-learn==1.9.1" "mlflow-skinny>=3.5" \
        "numpy>=1.26" "pandas>=2.1" "pyarrow>=15" "PyYAML>=6.0" "psycopg[binary]>=3.1" "paho-mqtt>=2.0" \
        "matplotlib>=3.8" "optuna>=4.0"
