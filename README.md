# OpiniON — Ciência da Computação (Machine Learning)

| | |
|---|---|
| **Nome da solução** | **OpiniON** — pulseira que detecta encontros entre pessoas e diz quão compatíveis são os seus gostos de filmes, e em quê |
| **Google Sites** | https://sites.google.com/cesar.school/opinion (texto em [`docs/google_sites.md`](docs/google_sites.md); a publicar) |
| **Deploy (no ar)** | http://opinion-cesar.northcentralus.cloudapp.azure.com/ (dashboard; endereços dos outros serviços em [Deploy para apresentação](#deploy-para-apresentação)) |
| **Relatório (template SBC)** | [`reports/relatorio_opinion.pdf`](reports/relatorio_opinion.pdf) (versão editável: [`relatorio_opinion_sbc.docx`](reports/relatorio_opinion_sbc.docx)) |

**Equipe de Desenvolvimento (Ciência da Computação)**

| Nome | E-mail | GitHub |
|---|---|---|
| João Pedro | jpsa@cesar.school | [@jpp000](https://github.com/jpp000) |
| Lucas Calabria | lvc@cesar.school | [@Lvcalabria06](https://github.com/Lvcalabria06) |
| Maria Júlia Dantas | mjdma@cesar.school | [@mariajuliadantas](https://github.com/mariajuliadantas) |
| Maria Luíza Dantas | mldt@cesar.school | [@maludantass](https://github.com/maludantass) |

**Equipe de Design**

| Nome | E-mail |
|---|---|
| Fábio André Oliveira Lins | faol@cesar.school |
| Marcus Vinicius Menezes Barbosa | mvmb@cesar.school |
| Pedro Mota | pom2@cesar.school |
| Rodrigo Quirino de Mello | rqm@cesar.school |

**Pergunta do modelo:** *duas pessoas acabaram de se encontrar. Quão compatíveis são os seus gostos de
filmes, e em quê?* É um problema de **agrupamento** ([D-019](docs/decisoes.md)): cada usuário vira um perfil
de gosto (fração de cada um dos 18 gêneros entre os filmes que curtiu), o agrupamento forma **tribos** de
gosto, e a compatibilidade do par (0–100%, em percentil) sai do modelo: é o quanto as duas pessoas estão nas
mesmas tribos ([D-020](docs/decisoes.md)). Os **caminhos** pessoa → gênero → pessoa só explicam "em quê" o par
combina. A pulseira acende (**≥ 70%**) ou vibra (**≥ 90%**) e mostra os gêneros que conectam os dois. Usuários, filmes e notas são **reais** (MovieLens 1M); só os encontros são simulados, ao acaso.

**Chegando agora?** Leia [`docs/contexto.md`](docs/contexto.md) e [`docs/status.md`](docs/status.md).
Agentes de IA: [`AGENTS.md`](AGENTS.md).

## Visão geral

```
MovieLens 1M ─► usuários, filmes, notas ─► banco
pulseira virtual ─► MQTT ─► ingestão ─► banco (encontros)
                     ▲                      └─► consumidor de inferência ─► feedback às duas pulseiras
Airflow: ingestão ─► perfis ─► experimentos (MLflow) ─► treino de produção (opinion-agrupamento@producao)
API (FastAPI) ─► dashboard
```

| Requisito | Onde está |
|---|---|
| CC1 dados e MQTT | `src/opinion/fontes/movielens.py`, `src/opinion/gerar_bootstrap.py`, `embedded/pulseira_virtual.py`, `src/opinion/ingestao.py` |
| CC2 pipeline e EDA | `src/opinion/pipeline/`, `dags/opinion_pipeline.py`, [`notebooks/eda_movielens.ipynb`](notebooks/eda_movielens.ipynb) (versão HTML ao lado) |
| CC3 baseline | K-means, k = 2…15, cotovelo e silhueta (`src/opinion/modelo/experimentos.py baseline`) |
| CC4 comparação | K-means × hierárquico × GMM (`... comparar`) |
| CC5 otimização | Optuna (TPE) por modelo (`... otimizar`) |
| CC6 validação | estabilidade (ARI em 5 folds), treino × validação, verificação complementar do gosto futuro (`src/opinion/modelo/metricas.py`) |
| CC7 integração | `src/opinion/modelo/producao.py`, `src/opinion/inferencia.py`, `src/opinion/inferencia_mqtt.py`, `api/` |
| CC8 Docker | `docker-compose.yml` |
| CC9 dashboard | `app/` ([cinco telas e roteiro de demonstração](app/README.md)) |

## Resultados

Detalhes e leitura em [`docs/status.md`](docs/status.md); tudo registrado no MLflow.

| Modelo (melhor k, validação) | k | Silhueta | Davies-Bouldin | Calinski-Harabasz | Estabilidade (ARI) |
|---|---|---|---|---|---|
| **K-means (produção)** | 3 | 0,234 | 1,36 | 271 | **0,97** |
| Hierárquico (Ward) | 3 | 0,210 | 1,43 | 258 | 0,58 |
| GMM (diagonal) | 2 | 0,233 | 2,00 | 159 | 0,75 |

O modelo de produção é o de maior silhueta entre os estáveis (ARI médio ≥ 0,8); hoje só o K-means passa. O
Optuna achou um hierárquico com silhueta 0,285, mas instável (ARI 0,53), e por isso reprovado.

Tribos: **Drama & Guerra**, **Comédia & Romance**, **Ação & Ficção científica**. Silhueta no teste 0,235
(treino 0,244), sem superajuste. A % de compatibilidade é a sobreposição das pertenças do par às tribos
(α = 1, τ = 0,02, fixos em `config/modelo.yaml`; [D-020](docs/decisoes.md)).

A verificação complementar do gosto futuro (só utilidade para o produto; agrupamento não tem resposta certa)
**não mostra relação consistente**: Spearman −0,014 na validação e 0,039 no teste. Perfis por gênero dizem
pouco sobre a nota exata que duas pessoas darão ao mesmo filme.

## Como rodar

**Antes de tudo (uma vez):**

1. `cp .env.example .env`
2. Baixe `https://files.grouplens.org/datasets/movielens/ml-1m.zip` pelo navegador e extraia em
   `data/externo/movielens/` (deve existir `data/externo/movielens/ml-1m/ratings.dat`). A licença proíbe
   redistribuir o MovieLens, por isso ele não está no repositório.

### Opção A — Docker (a solução inteira, um comando)

```bash
docker compose up --build
```

| Endereço | O que é |
|---|---|
| http://localhost:8501 | dashboard CC9 |
| http://localhost:8000/docs | API (Swagger) |
| http://localhost:5000 | MLflow (experimentos `opinion-agrupamento-*`, modelo `opinion-agrupamento@producao`) |
| http://localhost:8080 | Airflow (DAG `opinion_pipeline`, sem login) |
| http://localhost:8081 | Adminer (banco: sistema PostgreSQL, servidor `postgres`, credenciais do `.env`) |

Ordem: `carga` converte o MovieLens e carrega o banco → `pulseira-replay` publica os encontros pelo MQTT →
o Airflow roda ingestão, perfis, experimentos e o treino de produção → o consumidor de inferência e a API
passam a responder → a `pulseira-ao-vivo` gera encontros e recebe os sinais. Até o primeiro treino
terminar, `POST /compatibilidade` responde 503.

**Testado em 06/12/2026** (Windows 11, Docker Desktop com 8 GB), contando a partir do `up --build`: a carga
do MovieLens no banco termina em ~6 min, a API responde em ~8 min, as 25.200 mensagens da reprodução
chegam ao banco em ~15 min e a DAG (ingestão → perfis → experimentos → treino) leva ~6,5 min e registra
`opinion-agrupamento@producao`. O consumidor calculou cada encontro em ~6 ms, em média, e mandou o sinal
às duas pulseiras. Com menos de 8 GB para o Docker, o servidor do MLflow pode ser encerrado por falta de
memória (por isso ele roda com `--workers 1`).

Acompanhar:

- `docker compose logs -f inferencia`: cada encontro, a compatibilidade e o nível.
- `docker compose exec mosquitto mosquitto_sub -t "opinion/pulseira/#" -v`: as mensagens MQTT passando (encontros e
  feedback às pulseiras).
- `curl localhost:8000/saude`: deve mostrar `kmeans k=3 (α=1.0, τ=0.02)` depois do primeiro treino.

Rodar o pipeline de novo: `docker compose exec airflow airflow dags trigger opinion_pipeline` (acompanhe em
http://localhost:8080).

### Opção B — Python local

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt                    # instala também o pacote de src/

python -m opinion.fontes.movielens                     # MovieLens → data/reais/movielens/   (~7 s)
python -m opinion.gerar_bootstrap                      # encontros simulados → data/bootstrap/  (~3 s)
python -m opinion.carregar_historico_app               # usuários, filmes e notas → data/opinion.db (~15 s)
python -m opinion.pipeline.executar --fonte arquivos   # perfis → data/processed/perfis.parquet (~8 s)
python -m opinion.modelo.experimentos tudo             # baseline, comparação, Optuna → MLflow (~3 min)
python -m opinion.modelo.producao                      # régua, cortes, teste; registra @producao

uvicorn api.main:app --port 8000                       # API
streamlit run app/dashboard.py                         # dashboard (outro terminal)
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # MLflow (outro terminal)
```

Sem broker MQTT, a API funciona sozinha (`POST /compatibilidade`). Para ver a pulseira e o feedback, suba
um Mosquitto em `localhost:1883` e rode, cada um num terminal: `python -m opinion.ingestao`,
`python -m opinion.inferencia_mqtt` e `python -m embedded.pulseira_virtual ao-vivo --por-minuto 30`.
Fora do Docker, a API e o consumidor leem os dados do banco local; com `OPINION_FONTE_INFERENCIA=arquivos`
eles leem direto de `data/bootstrap/`.

### Deploy para apresentação

A solução está no ar em **http://opinion-cesar.northcentralus.cloudapp.azure.com/**, numa versão enxuta
com 4 containers (app, Airflow, MLflow e Postgres). Plano, arquivos e verificação em
[`docs/deploy.md`](docs/deploy.md) ([D-021](docs/decisoes.md)).

| Endereço | O que é |
|---|---|
| http://opinion-cesar.northcentralus.cloudapp.azure.com/ | dashboard CC9 |
| http://opinion-cesar.northcentralus.cloudapp.azure.com:8000/docs | API (Swagger) |
| http://opinion-cesar.northcentralus.cloudapp.azure.com:8000/saude | estado dos serviços e modelo servido |
| http://opinion-cesar.northcentralus.cloudapp.azure.com:5000 | MLflow |
| http://opinion-cesar.northcentralus.cloudapp.azure.com:8080 | Airflow (DAG `opinion_pipeline`) |

## Como testar

```bash
python -m pytest tests -q          # 71 testes: leitor, simulador, perfis (só o passado), agrupadores,
                                   # compatibilidade, métricas, produção, API, consumidor MQTT e estrutura
```

Exemplo na API:

```bash
curl -X POST localhost:8000/compatibilidade -H 'content-type: application/json' \
     -d '{"usuario_a": "usr-0012", "usuario_b": "usr-0345"}'
```

Responde algo como `{"compatibilidade": 82, "nivel": "luz_suave", "generos_conexao": ["Drama", "Crime",
"Action"], "tribo_a": {"id": 0, "nome": "Drama & Guerra", "pertenca": 0.81}, "tribo_b": {"id": 0, ...,
"pertenca": 1.0}, ...}`: os dois estão na mesma tribo, por isso a % é alta.

## Estrutura do repositório

Segue o item 6 da especificação do projeto. As pastas extras (`config/`, `docs/`, `tests/`, `infra/`)
são ajustes permitidos pelo próprio item 6.

```
/
├── data/                  externo/ (MovieLens baixado), reais/, bootstrap/, staging/, processed/: tudo gerado, fora do Git
├── notebooks/             EDA do MovieLens e das etapas de preparação (eda_movielens.ipynb + .html)
├── src/opinion/           pacote Python `opinion`
│   ├── fontes/            leitor do MovieLens 1M
│   ├── pipeline/          CC2: ingestão para o staging e perfis de gosto (as mesmas funções que a DAG chama)
│   ├── modelo/            CC3–CC7: agrupadores, compatibilidade, métricas, experimentos, produção
│   ├── gerar_bootstrap.py encontros simulados ao acaso entre os usuários
│   ├── ingestao.py        recebe as mensagens MQTT e grava no banco
│   ├── inferencia.py      compatibilidade de um par com o modelo de produção
│   ├── inferencia_mqtt.py consumidor que calcula cada encontro e devolve o feedback às pulseiras
│   └── indicadores.py     indicadores de operação para a API
├── embedded/              pulseira virtual (MQTT)
├── dags/                  DAG do Apache Airflow (opinion_pipeline)
├── api/                   API (FastAPI)
├── app/                   dashboard CC9 (Streamlit)
├── mlruns/                MLflow local (fora do Git, só o README é versionado)
├── reports/               relatório no template SBC: relatorio_opinion.pdf (final), .docx editável e fonte LaTeX em latex/
├── config/                parâmetros em YAML: fontes, simulação, pipeline, modelo
├── docs/                  contexto, decisões, status, dicionário de dados, contrato MQTT, fontes
├── tests/                 testes automáticos (pytest)
├── infra/                 Mosquitto e Dockerfile do Airflow
├── Dockerfile             imagem dos serviços Python
├── docker-compose.yml     a solução inteira com um comando
├── pyproject.toml         torna o pacote de src/ instalável (pip install -e .)
├── requirements.txt       dependências da solução
├── requirements-dev.txt   requirements.txt + Jupyter, pytest e o pacote em modo editável
└── README.md
```

## Pendências

Ficam em [`docs/status.md`](docs/status.md).
