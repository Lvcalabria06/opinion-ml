# Deploy para apresentação — plano e arquitetura

> **Decisão:** [D-021](decisoes.md) e [D-022](decisoes.md). **Estado:** no ar desde 10/12/2026 numa VM do Azure
> for Students (ver "Host usado" e [`status.md`](status.md)).
> Este arquivo é o roteiro completo: um agente ou uma pessoa deve conseguir implementar e subir o deploy
> só com ele, sem decisões em aberto. Siga as etapas na ordem e não pule as verificações.

## Objetivo e limites

Colocar o OpiniON no ar **só para a apresentação**, com o mínimo de peças: dashboard, API, simulação ao vivo
da pulseira, Airflow e MLflow acessíveis pelo navegador. **Não** é um ambiente de produção: não escala, não
tem alta disponibilidade e pode ser derrubado depois da apresentação.

- **4 containers** no lugar dos 12 do [`docker-compose.yml`](../docker-compose.yml), num arquivo novo
  `docker-compose.demo.yml`. O compose completo do CC8 **não muda** e continua sendo a entrega do CC8.
- **Host:** uma VM grátis da Oracle Cloud (Always Free, ARM). **Nada roda nas máquinas do time:** o build, o
  teste e a apresentação acontecem na VM. Localmente, só se editam os arquivos e se roda o `pytest`.
- **Zero mudança em `src/`, `api/`, `app/`, `dags/` e `embedded/`.** Tudo o que é novo fica em
  `docker-compose.demo.yml` e `infra/demo/`. O código já lê tudo de variáveis de ambiente.

## Arquitetura

![Deploy para apresentação: 4 containers numa VM Oracle Cloud](img/deploy_apresentacao.png)

O PNG é gerado a partir de [`img/deploy_apresentacao.svg`](img/deploy_apresentacao.svg); ao mudar a
arquitetura, edite o SVG e gere o PNG de novo. Dois detalhes do fluxo que o diagrama mostra e que vêm do
código:

- **O feedback passa pelo broker:** a inferência publica em `opinion/pulseira/{id}/feedback` e a pulseira
  recebe pelo MQTT; não há ligação direta entre as duas.
- **A inferência grava no PostgreSQL:** cada resultado vai para a tabela `inferencias`, que é de onde a API
  lê as inferências e os indicadores do dashboard.

| Container | Imagem | O que roda | Porta pública |
|---|---|---|---|
| `app` | `infra/demo/Dockerfile` (python:3.12-slim + mosquitto + supervisor) | mosquitto, ingestão, inferência, pulseira ao vivo, API, dashboard e o script de preparação | 8501, 8000 |
| `airflow` | `infra/airflow/Dockerfile` (já existe) | `airflow standalone` com a DAG `opinion_pipeline`, **com login** | 8080 |
| `mlflow` | `infra/demo/Dockerfile` (a mesma do `app`) | `mlflow server` com SQLite e artefatos no volume `mlflow-data` | 5000 |
| `postgres` | `postgres:16-alpine` | banco operacional | nenhuma |

**Por que 4 e não 1:** o Airflow precisa de um ambiente Python próprio (as dependências dele brigam com as
da API; ver o comentário em `infra/airflow/Dockerfile`). O Postgres fica porque a ingestão grava sem parar
enquanto o Airflow lê: com SQLite isso pode travar (`database is locked`), e o Postgres é o caminho já
testado de ponta a ponta.

### O que sai em relação ao compose completo

| Serviço do compose completo | No deploy |
|---|---|
| `mosquitto`, `ingestao`, `inferencia`, `pulseira-ao-vivo`, `api`, `dashboard` | viram processos do container `app` |
| `carga`, `pulseira-replay` | viram o script `infra/demo/preparar.sh`, que roda uma vez a cada subida do `app` |
| `adminer` | sai |
| MQTT acessível de fora | sai: a porta 1883 só existe dentro do `app`, então a pulseira física do Design não conecta |

### Ordem de subida

1. `postgres` e `mlflow` sobem e ficam saudáveis.
2. O `app` sobe o supervisord, que inicia o mosquitto e o `preparar.sh`. O script:
   1. baixa o MovieLens 1M da GroupLens, se ainda não estiver em `data/externo/movielens/ml-1m/`;
   2. converte o MovieLens, gera o bootstrap (só se não existir) e carrega usuários, filmes e notas no Postgres;
   3. inicia ingestão, inferência, API e dashboard;
   4. publica as 12 semanas históricas pelo MQTT (só se o banco ainda não tiver todos os encontros) e espera
      a ingestão gravar tudo;
   5. inicia a pulseira ao vivo e cria `data/.historico_pronto`.
3. O healthcheck do `app` só passa com `data/.historico_pronto` presente e `GET /saude` respondendo.
4. O `airflow` só sobe com o `app` saudável. A DAG roda sozinha (ingestão → perfis → experimentos →
   treino de produção) e registra `opinion-agrupamento@producao` no MLflow.
5. A inferência e a API passam a usar o modelo (até lá, `POST /compatibilidade` responde 503 e a inferência
   espera até `OPINION_ESPERA_MODELO_S` segundos).

**Tempo esperado da primeira subida:** ~20 a 25 min depois do build, com base no teste do compose completo
em 06/12/2026 (carga ~6 min, reprodução ~15 min, DAG ~6,5 min). Nas subidas seguintes, o replay é pulado.

## Arquivos a criar

Os conteúdos abaixo são a referência. Copie-os como estão e só ajuste se uma verificação falhar; nesse
caso, registre o ajuste aqui.

### `docker-compose.demo.yml` (raiz)

```yaml
# OpiniON — deploy para apresentação (D-021, docs/deploy.md): 4 containers.
# O compose completo (CC8) continua em docker-compose.yml.
#
#   docker compose -f docker-compose.demo.yml up -d --build
#
#   app       dashboard :8501, API :8000 (+ mosquitto, ingestão, inferência e pulseira ao vivo por dentro)
#   airflow   DAG opinion_pipeline :8080 (usuário admin; senha gerada, ver docs/deploy.md)
#   mlflow    experimentos e modelo registrado :5000
#   postgres  banco, sem porta aberta

name: opinion-demo

x-env: &env
  DATABASE_URL: postgresql://${POSTGRES_USER:-opinion}:${POSTGRES_PASSWORD:?defina POSTGRES_PASSWORD no .env}@postgres:5432/${POSTGRES_DB:-opinion}
  MLFLOW_TRACKING_URI: http://mlflow:5000
  MLFLOW_DISABLE_AGENT_HINT: "1"
  OPINION_SEGREDO_TOKEN: ${OPINION_SEGREDO_TOKEN:?defina OPINION_SEGREDO_TOKEN no .env}
  PYTHONUNBUFFERED: "1"

x-app-build: &app-build
  context: .
  dockerfile: infra/demo/Dockerfile

services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-opinion}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?defina POSTGRES_PASSWORD no .env}
      POSTGRES_DB: ${POSTGRES_DB:-opinion}
    volumes:
      - pg-data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $${POSTGRES_USER:-opinion}"]
      interval: 3s
      retries: 20
    restart: unless-stopped

  mlflow:
    build: *app-build
    command: >-
      mlflow server --host 0.0.0.0 --port 5000 --workers 1
      --backend-store-uri sqlite:////mlflow/mlflow.db
      --artifacts-destination /mlflow/artifacts
      --allowed-hosts "mlflow,mlflow:5000,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,${PUBLIC_HOST:?defina PUBLIC_HOST no .env},${PUBLIC_HOST}:5000"
    ports: ["5000:5000"]
    volumes:
      - mlflow-data:/mlflow
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"]
      interval: 5s
      retries: 30
    restart: unless-stopped

  app:
    build: *app-build
    # mesmo usuário do Airflow: os dois escrevem em ./data
    user: "${AIRFLOW_UID:-1000}:0"
    command: sh -c "rm -f /app/data/.historico_pronto && exec supervisord -c /app/infra/demo/supervisord.conf"
    environment:
      <<: *env
      MQTT_HOST: localhost
      MQTT_PORT: "1883"
      OPINION_API_URL: http://localhost:8000
      OPINION_ESPERA_MODELO_S: "3600"
      OPINION_DASHBOARD_ATUALIZACAO_S: ${OPINION_DASHBOARD_ATUALIZACAO_S:-5}
      ENCONTROS_POR_MINUTO: ${ENCONTROS_POR_MINUTO:-20}
    ports: ["8000:8000", "8501:8501"]
    volumes:
      - ./data:/app/data
    depends_on:
      postgres: {condition: service_healthy}
      mlflow: {condition: service_healthy}
    healthcheck:
      test: ["CMD-SHELL", "test -f /app/data/.historico_pronto && python -c \"import urllib.request; urllib.request.urlopen('http://localhost:8000/saude')\""]
      interval: 15s
      timeout: 10s
      retries: 240          # até 60 min para a carga e a reprodução
      start_period: 30s
    restart: unless-stopped

  airflow:
    build:
      context: .
      dockerfile: infra/airflow/Dockerfile
    command: airflow standalone
    user: "${AIRFLOW_UID:-1000}:0"
    environment:
      <<: *env
      OPINION_HOME: /opt/opinion
      OPINION_DATA_DIR: /opt/opinion/data
      OPINION_FONTE: banco
      PYTHONPATH: /opt/opinion/src
      AIRFLOW__CORE__DAGS_FOLDER: /opt/opinion/dags
      AIRFLOW__CORE__LOAD_EXAMPLES: "False"
      AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION: "False"   # a DAG roda sozinha ao subir
      AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS: "False" # com login (fica exposto na internet)
      AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS: "admin:admin"
      AIRFLOW__API__PORT: "8080"
    ports: ["8080:8080"]
    volumes:
      - ./src:/opt/opinion/src:ro
      - ./config:/opt/opinion/config:ro
      - ./dags:/opt/opinion/dags:ro
      - ./data:/opt/opinion/data
    depends_on:
      app: {condition: service_healthy}
      mlflow: {condition: service_healthy}
    restart: unless-stopped

volumes:
  pg-data:
  mlflow-data:
```

### `infra/demo/Dockerfile`

```dockerfile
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
```

### `infra/demo/supervisord.conf`

```ini
; Processos do container app (D-021). O preparar.sh inicia os demais na ordem certa.
[supervisord]
nodaemon=true
logfile=/dev/null
logfile_maxbytes=0
pidfile=/tmp/supervisord.pid

[unix_http_server]
file=/tmp/supervisor.sock

[supervisorctl]
serverurl=unix:///tmp/supervisor.sock

[rpcinterface:supervisor]
supervisor.rpcinterface_factory = supervisor.rpcinterface:make_main_rpcinterface

[program:mosquitto]
command=mosquitto -c /etc/mosquitto/opinion.conf
priority=10
autorestart=true
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true

[program:preparar]
command=/app/infra/demo/preparar.sh
directory=/app
priority=20
autorestart=false
startsecs=0
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true

[program:ingestao]
command=python -m opinion.ingestao
directory=/app
autostart=false
autorestart=true
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true

[program:inferencia]
command=python -m opinion.inferencia_mqtt
directory=/app
autostart=false
autorestart=true
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true

[program:api]
command=uvicorn api.main:app --host 0.0.0.0 --port 8000
directory=/app
autostart=false
autorestart=true
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true

[program:dashboard]
command=streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
directory=/app
autostart=false
autorestart=true
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true

[program:pulseira-ao-vivo]
command=python -m embedded.pulseira_virtual ao-vivo --por-minuto %(ENV_ENCONTROS_POR_MINUTO)s
directory=/app
autostart=false
autorestart=true
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true
```

### `infra/demo/preparar.sh`

```sh
#!/bin/sh
# Prepara os dados e inicia os processos na ordem certa (container app, D-021).
# Faz o papel dos serviços carga e pulseira-replay do docker-compose.yml.
set -eu
cd /app
SUP="supervisorctl -c /app/infra/demo/supervisord.conf"
ML=data/externo/movielens

if [ ! -f "$ML/ml-1m/ratings.dat" ]; then
  echo "[preparar] baixando o MovieLens 1M da GroupLens"
  mkdir -p "$ML"
  python -c "import urllib.request; urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', '$ML/ml-1m.zip')"
  python -m zipfile -e "$ML/ml-1m.zip" "$ML/"
  rm -f "$ML/ml-1m.zip"
fi

echo "[preparar] convertendo o MovieLens e carregando o banco"
python -m opinion.fontes.movielens
python -m opinion.gerar_bootstrap --pular-se-existir
python -m opinion.carregar_historico_app

$SUP start ingestao inferencia api dashboard
sleep 8   # a ingestão precisa assinar os tópicos antes do replay

# código 3 = falta histórico no banco; 0 = completo; qualquer outro = erro (o script para)
set +e
python - <<'EOF'
import sys
import pandas as pd
from opinion.db import Banco
from opinion.mundo import PASTA_BOOTSTRAP
esperado = len(pd.read_csv(PASTA_BOOTSTRAP / "pulseira" / "encontros.csv", usecols=["encontro_id"]))
n = Banco().um("SELECT COUNT(*) FROM encontros")[0]
print(f"[preparar] {n:,} de {esperado:,} encontros históricos no banco")
sys.exit(3 if n < esperado else 0)
EOF
falta=$?
set -e
if [ "$falta" -eq 3 ]; then
  echo "[preparar] publicando o histórico pelo MQTT"
  python -m embedded.pulseira_virtual replay
elif [ "$falta" -ne 0 ]; then
  echo "[preparar] erro ao contar os encontros no banco" >&2
  exit 1
fi
python -m opinion.aguardar_ingestao

$SUP start pulseira-ao-vivo
touch data/.historico_pronto
echo "[preparar] pronto: histórico no banco e pulseira ao vivo rodando"
```

### `infra/demo/provisionar_vm.sh`

Roda **uma vez na VM**, como o usuário `ubuntu`, depois do `git clone`.

```bash
#!/usr/bin/env bash
# Prepara uma VM Ubuntu (Oracle Always Free, ARM) para o deploy de apresentação (D-021).
set -euo pipefail

# 4 GB de swap como folga para o Airflow e os experimentos
if ! sudo swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

# O Ubuntu da Oracle traz regras de iptables que só liberam a porta 22
for porta in 8501 8000 8080 5000; do
  sudo iptables -C INPUT -p tcp --dport "$porta" -j ACCEPT 2>/dev/null \
    || sudo iptables -I INPUT 1 -p tcp --dport "$porta" -j ACCEPT
done
sudo netfilter-persistent save 2>/dev/null || true

# Docker Engine + plugin compose (depois do firewall, para não salvar as regras do Docker junto)
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# ./data é compartilhado entre app e airflow, que rodam com o UID deste usuário
mkdir -p data
sudo chown -R "$(id -u)":0 data
chmod -R g+rwX data

echo "Pronto. Saia e entre de novo no SSH (grupo docker) e siga docs/deploy.md, etapa 3."
```

### `.dockerignore` (raiz)

Sem ele, cada build manda a pasta `data/` inteira (MovieLens, bootstrap, staging) para o Docker. Nenhum
Dockerfile do projeto copia o que está listado aqui, então o compose completo continua funcionando.

```
.git
.venv
data
mlruns
notebooks
reports
**/__pycache__
.pytest_cache
.env
*.db
```

### Mudanças em arquivos existentes

- `.env.example`: acrescentar, comentado, o bloco do deploy:
  ```
  # Deploy para apresentação (docker-compose.demo.yml, docs/deploy.md)
  # PUBLIC_HOST=<IP público da VM>       # entra no --allowed-hosts do MLflow
  # AIRFLOW_UID=1000                     # na VM: o resultado de  id -u
  ```
- `README.md`, `docs/status.md`, `AGENTS.md`: só documentação (já apontam para este arquivo).

## Plano de implementação

Cada etapa tem um critério de pronto. Não avance sem ele.

### Etapa 1 — arquivos (edição local, nada rodando)

1. Crie os arquivos da seção anterior.
2. Confira que nenhum Dockerfile copia algo listado no `.dockerignore`
   (`grep -n COPY Dockerfile infra/*/Dockerfile`).
3. `chmod +x infra/demo/preparar.sh infra/demo/provisionar_vm.sh` e confirme que o bit de execução vai para o
   Git (`git ls-files -s infra/demo` mostra `100755`).
4. `python -m pytest tests -q`.
5. Commit e push numa branch, para a VM poder clonar (ver a etapa 3).

**Pronto quando:** pytest verde e a branch publicada.

### Etapa 2 — VM na Oracle (precisa de uma pessoa do grupo)

Feito por quem tem a conta (pede cartão de crédito só para verificar; o Always Free não cobra).

1. **Compute → Instances → Create instance:**
   - Image: **Canonical Ubuntu 24.04** (a variante aarch64 aparece quando o shape é ARM).
   - Shape: **VM.Standard.A1.Flex**, **2 OCPU, 12 GB** (limite atual do Always Free).
   - Rede: VCN padrão, sub-rede pública, **atribuir IPv4 público**.
   - SSH: cole a chave pública de quem vai implementar.
   - Se aparecer *"Out of capacity"*: tente outro Availability Domain ou outra hora.
2. **Networking → VCN → Security List da sub-rede → Add Ingress Rules:** origem `0.0.0.0/0`, TCP, portas
   `8501`, `8000`, `8080` e `5000` (uma regra cada, ou o intervalo separado por vírgula).
3. Passe o **IP público** e o usuário (`ubuntu`) para quem vai implementar.

**Pronto quando:** `ssh ubuntu@<IP>` conecta.

### Etapa 3 — provisionar, subir e validar na VM

```bash
ssh ubuntu@<IP>
git clone https://github.com/Lvcalabria06/opinion-ml.git && cd opinion-ml   # repositório do grupo
git switch <branch do deploy>          # enquanto o deploy não estiver na main
bash infra/demo/provisionar_vm.sh
exit                                    # e entre de novo, para valer o grupo docker
ssh ubuntu@<IP> && cd opinion-ml
cp .env.example .env
```

Edite o `.env` da VM (ele **nunca** vai para o Git):

```
POSTGRES_PASSWORD=<gere: python3 -c "import secrets; print(secrets.token_urlsafe(24))">
OPINION_SEGREDO_TOKEN=<gere: python3 -c "import secrets; print(secrets.token_hex(32))">
AIRFLOW_UID=1000                        # o resultado de  id -u
PUBLIC_HOST=<IP público da VM>
```

Trocar o `OPINION_SEGREDO_TOKEN` é seguro aqui: a VM não tem `data/bootstrap/`, então o bootstrap é gerado
com o segredo novo (ver [D-002](decisoes.md)).

```bash
docker compose -f docker-compose.demo.yml up -d --build
docker compose -f docker-compose.demo.yml logs -f app        # até "[preparar] pronto"
```

O `up -d` pode ficar parado até o `app` ficar saudável (~20 min na primeira vez), porque o `airflow` só é
criado depois disso. É o esperado: acompanhe os logs em outro terminal.

Se o repositório for privado, o `git clone` precisa de credencial (deploy key ou token de leitura).

Valide primeiro a configuração, antes do build:
`docker compose -f docker-compose.demo.yml config --quiet` (sem saída = ok).

Durante a DAG, meça a memória: `docker stats --no-stream`. A soma deve ficar abaixo de ~9 GB (a VM tem
12 GB + 4 GB de swap).

Se algo falhar, corrija na branch, faça push, `git pull` na VM e
`docker compose -f docker-compose.demo.yml up -d --build` de novo. Registre a correção neste arquivo.

**Pronto quando:** a [verificação](#verificação-de-ponta-a-ponta) passa inteira, testada de fora da VM
(pelo navegador ou `curl` de outra máquina).

### Etapa 4 — documentar e entregar

1. Atualize `docs/status.md` (estado do deploy, data, endereços) e registre aqui qualquer ajuste feito nos
   arquivos de referência.
2. Commits na branch do deploy, mensagem em inglês com prefixo curto (ex.: `Deploy: demo compose with
   Airflow and MLflow`), **sem coautoria de IA** ([AGENTS.md](../AGENTS.md)). PR para a `main` só com o
   pedido do time.

## Host usado (10/12/2026): Azure for Students

A Oracle recusou o cadastro ([D-022](decisoes.md)); as etapas 1, 3 e 4 valem igual, e a etapa 2 foi trocada
por estes comandos no Cloud Shell do portal do Azure (assinatura "Azure for Students"):

```bash
az group create -n opinion-demo -l northcentralus
az vm create -g opinion-demo -n opinion-demo --image Ubuntu2404 --size Standard_B4as_v2 \
  --admin-username ubuntu --ssh-key-values '<chave pública>' --public-ip-sku Standard \
  --public-ip-address-allocation static --os-disk-size-gb 64 --storage-sku StandardSSD_LRS
az vm open-port -g opinion-demo -n opinion-demo --port 8501,8000,8080,5000 --priority 1010
```

- **Limites da assinatura de estudante:** só as regiões `northcentralus`, `canadacentral`, `italynorth`,
  `switzerlandnorth` e `belgiumcentral`, e cota zero em várias famílias (`D4as_v4` e `DASv5` foram recusados).
  `B4as_v2` passou. Para ver as cotas: `az vm list-usage -l northcentralus -o table`.
- **Endereços:** dashboard `http://opinion-cesar.northcentralus.cloudapp.azure.com` (porta 80; também
  `:8501`), API `:8000`, Airflow `:8080`, MLflow `:5000`. O nome é o rótulo DNS grátis do IP público
  (`az network public-ip update -g opinion-demo -n <ip> --dns-name opinion-cesar`, mais
  `az vm open-port ... --port 80 --priority 1020`); o IP fixo `20.25.211.9` também responde. Na VM, o
  `.env` tem `PUBLIC_DNS` com esse nome, para o MLflow aceitar os dois endereços. A senha do Airflow fica
  só na VM (checagem 4 da verificação).
- **Testes:** o `pytest` rodou na VM, num container `python:3.12-slim` com `git` instalado (71 passaram).
- **Medido na primeira subida:** build + carga + replay ~10 min; a DAG terminou em ~3 min; memória
  ~4,6 GB somando os 4 containers.
- **Ligar e desligar:** `az vm deallocate -g opinion-demo -n opinion-demo` para de cobrar a CPU (o disco e o
  IP continuam, centavos por dia); `az vm start -g opinion-demo -n opinion-demo` religa, e os containers
  voltam sozinhos (`restart: unless-stopped`) em poucos minutos. O IP é estático e não muda.
- **Depois da apresentação:** `az group delete -n opinion-demo` apaga tudo.

## Verificação de ponta a ponta

Troque `<host>` pelo IP público da VM e rode de fora dela.

| # | Checagem | Comando ou ação | Esperado |
|---|---|---|---|
| 1 | Containers | `docker compose -f docker-compose.demo.yml ps` | `postgres`, `mlflow` e `app` *healthy*; `airflow` *running* |
| 2 | Preparação | `logs app` | `Ingestão completa: 25,200 encontros` (ou "Contagem parada…") e `[preparar] pronto` |
| 3 | API | `curl http://<host>:8000/saude` | JSON com o banco e o MQTT ok |
| 4 | Airflow | abrir `http://<host>:8080`, usuário `admin`, senha de `docker compose -f docker-compose.demo.yml exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated` | DAG `opinion_pipeline` termina com sucesso (~7 min) |
| 5 | MLflow | abrir `http://<host>:5000` | experimentos `opinion-agrupamento-*` e o modelo `opinion-agrupamento` com o alias `producao` |
| 6 | Modelo servido | `curl http://<host>:8000/saude` de novo | mostra `kmeans k=3 (α=1.0, τ=0.02)` |
| 7 | Compatibilidade | `curl -X POST http://<host>:8000/compatibilidade -H 'content-type: application/json' -d '{"usuario_a": "usr-0012", "usuario_b": "usr-0345"}'` | 200 com `compatibilidade`, `nivel` e gêneros |
| 8 | Dashboard | abrir `http://<host>:8501`, tela Pulseiras ao vivo, modo Automático | encontros novos chegando e as duas pulseiras sinalizando |
| 9 | Demais telas | Mapa, Modelo, Dados, Operação | carregam sem erro; Operação mostra o treino do Airflow com sucesso |
| 10 | Banco fechado | `nc -zv <host> 5432` e `nc -zv <host> 1883` de fora da VM | conexão recusada ou sem resposta |

## Problemas conhecidos e solução

| Sintoma | Causa | Solução |
|---|---|---|
| MLflow responde `Invalid Host header` no navegador | o host público não está no `--allowed-hosts` | conferir `PUBLIC_HOST` no `.env` e recriar o mlflow (`up -d mlflow`) |
| `PermissionError` no Airflow ou no app ao gravar em `data/` | UID diferente do dono de `./data` | `AIRFLOW_UID=$(id -u)` no `.env` e `sudo chown -R $(id -u):0 data && chmod -R g+rwX data` |
| Porta não abre de fora, mas `curl localhost:<porta>` na VM funciona | Security List ou iptables da Oracle | conferir as Ingress Rules (etapa 2); em `sudo iptables -L FORWARD -n --line-numbers`, as regras `DOCKER-USER`/`DOCKER-FORWARD` devem vir antes do `REJECT`; se não vierem, `sudo systemctl restart docker` |
| `app` nunca fica *healthy* | `preparar.sh` falhou (rede, MovieLens, banco) | `logs app`, corrigir e `docker compose -f docker-compose.demo.yml restart app` |
| `POST /compatibilidade` responde 503 | a DAG ainda não terminou o primeiro treino | esperar a DAG (checagem 4) |
| MLflow ou Airflow reiniciam no meio da DAG | falta de memória | conferir o swap (`swapon --show`) e `docker stats` |
| *"Out of capacity"* ao criar a VM | sem VM ARM livre na região | outro Availability Domain, outra hora ou outra região |
| Senha do Airflow mudou | o arquivo de senhas é recriado junto com o container | ler de novo (checagem 4) |
| Ninguém consegue criar a conta, ou nunca há VM ARM livre | limite da Oracle | não há outra nuvem grátis que aguente os 4 containers: o grupo decide por uma VM paga pequena (o mesmo roteiro serve para qualquer Ubuntu com Docker) |

## Operação durante a apresentação

- Subir: `docker compose -f docker-compose.demo.yml up -d` (sem `--build`, se nada mudou).
- Retreinar ao vivo: botão *Trigger* na DAG, ou
  `docker compose -f docker-compose.demo.yml exec airflow airflow dags trigger opinion_pipeline`.
- Mais ou menos encontros: `ENCONTROS_POR_MINUTO` no `.env` e `up -d app`.
- Parar mantendo os dados: `docker compose -f docker-compose.demo.yml down`.
- Zerar tudo: `docker compose -f docker-compose.demo.yml down -v` (apaga banco e MLflow; o MovieLens e o
  bootstrap em `./data` ficam).
- Depois da apresentação: desligar ou apagar a VM no painel da Oracle.

## Riscos aceitos (só para apresentação)

- **HTTP sem TLS** nas quatro portas.
- **MLflow sem senha:** qualquer pessoa com o IP pode ver e editar experimentos. Aceitável por algumas horas;
  apague a VM depois.
- **Airflow com senha gerada** e usuário `admin` (não use senha pessoal).
- **Um só fornecedor:** a Oracle é o único caminho grátis; sem ela, a alternativa é paga (ver Problemas conhecidos).
- **MQTT fechado para fora:** a pulseira física não conecta. Se precisar, publique a porta 1883 no `app` e
  libere-a na Security List (o broker é anônimo; ver `infra/mosquitto/mosquitto.conf`).

## Regras do projeto que continuam valendo

- O MovieLens e tudo o que deriva dele ficam fora do Git: o download acontece dentro da VM, em `./data`, que
  está no `.gitignore`. Nada de dados na imagem.
- O treino e a inferência usam as mesmas funções de sempre (`perfil_generos`, `opinion.modelo.producao`): o
  deploy só muda onde os processos rodam.
- Segredos só no `.env` da VM.
