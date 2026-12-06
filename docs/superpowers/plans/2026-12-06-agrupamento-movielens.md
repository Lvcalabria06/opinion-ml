# OpiniON por agrupamento (MovieLens 1M) — Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** trocar o miolo supervisionado (Last.fm, amizade) por um modelo de agrupamento sobre o MovieLens 1M que devolve a compatibilidade de gosto de duas pessoas que se encontraram, limpar o projeto e manter tudo rodando com `docker compose up --build`.

**Architecture:** o leitor converte o MovieLens para o esquema do projeto; o simulador gera só usuários com pulseira, encontros e status; o pipeline monta o perfil de 18 gêneros de cada usuário; três agrupadores (K-means, hierárquico, GMM) são comparados e otimizados no MLflow; o modelo de produção (agrupador + régua de percentil + cortes) é usado pela API e pelo consumidor MQTT, que devolve o nível do sinal à pulseira.

**Tech Stack:** Python 3.12, pandas, scikit-learn 1.9.1, Optuna, MLflow, FastAPI, Streamlit, paho-mqtt, PostgreSQL/SQLite, Airflow 3.1, Docker Compose, Jupyter.

**Spec:** [`docs/superpowers/specs/2026-12-06-agrupamento-movielens-design.md`](../specs/2026-12-06-agrupamento-movielens-design.md) e, para a API, a seção 10 da [especificação do dashboard](https://claude.ai/artifact/3oeCT3nMEe9u5hRUWwYCjA).

## Global Constraints

- **Sem branch, sem worktree, sem commit, sem push:** tudo na `main`; ao fim, os comandos de commit vão para o Lucas rodar (sem `Co-Authored-By`).
- Código, nomes e docs em português, identificadores sem acento.
- Parâmetros em YAML em `config/`, nunca fixos no código.
- Dados do MovieLens **não vão para o Git** (licença proíbe redistribuição): `data/externo/`, `data/reais/movielens/`, `data/bootstrap/`, `data/staging/`, `data/processed/` ficam no `.gitignore`.
- Fonte citada: MovieLens 1M, GroupLens; Harper & Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4).
- **Só o passado:** o perfil usado num encontro considera apenas notas com `criado_em < inicio`.
- Escolhas (k, τ, α, modelo, cortes) na **validação**; o teste é medido uma vez.
- Níveis do sinal são os do contrato MQTT: `nenhum`, `periferico_leve` (≥ 70), `periferico_perceptivel` (≥ 90).
- Cada etapa do pipeline é uma função chamada pela DAG e por `python -m opinion.pipeline.executar`.
- `docker compose up --build` sobe tudo com um comando; nenhum serviço pode depender de passo manual além de extrair o zip em `data/externo/movielens/ml-1m/`.
- Testes: `python -m pytest tests -q` verde ao fim de cada tarefa.

## Review Focus

1. **Usuário sem perfil** (nenhuma nota antes do instante, ou id inexistente): a API responde 404/`"sem_dados"` e o consumidor MQTT manda `nenhum`, sem quebrar — teste na Tarefa 6 e na 8.
2. **Par com a mesma pessoa** (`usuario_a == usuario_b`): 422 na API, ignorado no consumidor — teste na Tarefa 8.
3. **Dataset ausente** em `data/externo/movielens/ml-1m/`: o leitor falha com mensagem que diz onde extrair o zip — teste na Tarefa 2.
4. **Encontro antes de qualquer nota do usuário** (perfil vazio no instante): perfil zero tratado como "sem dados", nunca divisão por zero — teste na Tarefa 3.
5. **API sem modelo registrado** (primeira subida do Docker): `/compatibilidade` responde 503 com mensagem clara, `/saude` continua 200 — teste na Tarefa 8.

---

### Task 1: Limpeza do projeto

**Files:**
- Delete: `data/reais/amazon2023/`, `data/reais/lastfm/`, `data/externo/lastfm/`, `data/bootstrap/` (tudo), `notebooks/eda_encontros.ipynb`, `notebooks/eda_encontros.html`
- Delete: `src/opinion/fontes/amazon2023.py`, `src/opinion/fontes/lastfm.py`, `src/opinion/checkpoint1.py`, `src/opinion/checkpoint2.py`, `src/opinion/validacao_simulacao.py`, `src/opinion/consultar.py`, `src/opinion/verificar_replay.py`, `src/opinion/sinal_categoria.py`
- Delete: `src/opinion/pipeline/label.py`, `features.py`, `compatibilidade.py`, `tempo.py`, `preparacao.py`; `src/opinion/modelo/treinar.py`, `comparar.py`, `otimizar.py`, `validar.py`, `pontuar.py`, `producao.py`
- Delete: `config/cenarios_sensibilidade.yaml`; `docs/comparacao_modelos.md`, `docs/match_por_midia.md`, `docs/otimizacao.md`, `docs/validacao_cruzada.md`, `docs/validacao_simulacao.md`; specs e planos antigos em `docs/superpowers/` (lastfm, cc5-cc6, reorganizacao); todos os arquivos de `tests/` exceto `test_estrutura.py`
- Delete: `requirements-ml.txt`, `requirements-analise.txt` → Create `requirements-dev.txt` (`-r requirements.txt`, `jupyter`, `pytest`, `-e .`); Modify `requirements.txt` (une runtime + o que era de ML: numpy, pandas, pyarrow, PyYAML, paho-mqtt, psycopg[binary], scikit-learn==1.9.1, mlflow, optuna, matplotlib, fastapi, uvicorn[standard], streamlit, requests, httpx, plotly)
- Modify: `.gitignore` (acrescentar `data/bootstrap/`, `data/reais/movielens/`), `Dockerfile` e `infra/airflow/Dockerfile` (só `requirements.txt`)
- Modify: `src/opinion/ingestao.py` (remover `_avisar` e o uso de `sinal_categoria`), `src/opinion/db.py` (remover tabelas `seguidores`, `interacoes`, `avisos_proximidade`), `src/opinion/carregar_historico_app.py` (`TABELAS` só usuarios, obras, avaliacoes)
- Test: `tests/test_estrutura.py`

**Interfaces:**
- Produces: projeto sem o supervisionado; `db.Banco` com o esquema enxuto (usuarios, obras, avaliacoes, mqtt_mensagens, encontros, interesses, status_pulseira, inferencias).

- [ ] **Step 1:** Ajustar `tests/test_estrutura.py` para exigir as pastas da especificação (`data notebooks src embedded dags api app mlruns reports`) e `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `README.md`, e para falhar se existir qualquer um de `src/opinion/pipeline/label.py`, `src/opinion/modelo/treinar.py`, `requirements-ml.txt`.
- [ ] **Step 2:** Rodar `python -m pytest tests/test_estrutura.py -q` → FAIL (arquivos antigos existem).
- [ ] **Step 3:** Apagar e ajustar os arquivos listados. Imports quebrados que sobrarem (`dags/`, `api/`, `app/`, `inferencia*.py`, `indicadores.py`) ficam para as tarefas 5–9; aqui só não podem quebrar `import opinion.db`, `opinion.ingestao`, `opinion.contrato`, `embedded.pulseira_virtual`.
- [ ] **Step 4:** Rodar `python -m pytest tests -q` → PASS e `python -c "import opinion.db, opinion.ingestao, opinion.contrato, embedded.pulseira_virtual"` sem erro.
- [ ] **Step 5:** Sem commit.

### Task 2: Leitor do MovieLens 1M

**Files:**
- Create: `src/opinion/fontes/movielens.py`, `tests/test_movielens.py`
- Modify: `config/fontes.yaml` (substituir o conteúdo pela seção `movielens: {pasta: data/externo/movielens/ml-1m, saida: data/reais/movielens, fim_das_notas: "2026-07-05"}`)

**Interfaces:**
- Produces: `converter(pasta: Path, saida: Path, fim_das_notas: str) -> dict` grava em `saida`:
  - `usuarios.csv`: `usuario_id` (`usr-0001`…), `idade`, `sexo`, `profissao`
  - `obras.csv`: `obra_id` (`ml-1`…), `titulo`, `midia` (`filme`), `generos` (`Action|Comedy`), `popularidade` (nº de notas / máx.)
  - `avaliacoes.csv`: `avaliacao_id`, `usuario_id`, `obra_id`, `nota`, `criado_em` (ISO; datas deslocadas por uma constante para a última nota cair em `fim_das_notas`)
  - devolve `{"usuarios": 6040, "obras": 3883, "avaliacoes": 1000209, "generos": 18}` para os dados reais.
- CLI: `python -m opinion.fontes.movielens`.
- Constante `GENEROS` (os 18 do README, na ordem dele) em `fontes/movielens.py`.

- [ ] **Step 1:** Testes com um mini-dataset em `tmp_path` (3 usuários, 3 filmes, 5 notas, separador `::`, codificação latin-1):
  `test_converte_esquema` (colunas exatas acima; `usr-0001`; `generos == "Animation|Children's|Comedy"`), `test_ordem_das_datas_preservada` (diferenças entre `criado_em` iguais às dos timestamps; máximo == `fim_das_notas`), `test_pasta_ausente_explica` (`pytest.raises(FileNotFoundError, match="ml-1m")`).
- [ ] **Step 2:** `python -m pytest tests/test_movielens.py -q` → FAIL.
- [ ] **Step 3:** Implementar com `pd.read_csv(sep="::", engine="python", encoding="latin-1")`.
- [ ] **Step 4:** Testes PASS; rodar `python -m opinion.fontes.movielens` e conferir as contagens 6040 / 3883 / 1000209 / 18.
- [ ] **Step 5:** Sem commit.

### Task 3: Simulador enxuto (pulseira) e carga no banco

**Files:**
- Rewrite: `src/opinion/gerar_bootstrap.py`, `config/simulacao.yaml`, `src/opinion/mundo.py` (só `RAIZ`, `PASTA_BOOTSTRAP`, `carregar_config`)
- Modify: `embedded/pulseira_virtual.py` (`carregar_fila` tolera `interesses.csv` ausente)
- Test: `tests/test_bootstrap.py`

**Interfaces:**
- Consumes: saída da Tarefa 2 em `data/reais/movielens/`.
- Produces: `gerar(cfg: dict, reais: Path, saida: Path) -> dict` grava
  - `historico_app/usuarios.csv` (`usuario_id`, `pulseira_id`, `data_cadastro`), `obras.csv`, `avaliacoes.csv` (cópia)
  - `pulseira/encontros.csv` (`encontro_id`, `pulseira_id`, `usuario_a`, `usuario_b`, `inicio`, `duracao_s`, `rssi_medio`, `local`) e `pulseira/status.csv` (`pulseira_id`, `usuario`, `modo`, `ts`), com `usuario_a/b` = tokens do dia (`contrato.token_do_dia`).
  - CLI `python -m opinion.gerar_bootstrap [--pular-se-existir]`.
- `config/simulacao.yaml`: `semente: 7`, `inicio: 2026-07-06`, `semanas: 12`, `encontros_por_dia: 300`, `locais` (os 4 de `contrato.LOCAIS` com pesos), `duracao_s: {min: 60, max: 5400}`, `rssi: {min: -85, max: -45}`, `fracao_discreto: 0.3`.

- [ ] **Step 1:** Testes com mini-dataset: `test_encontros_sem_mesma_pessoa`, `test_encontros_no_periodo` (todos entre `inicio` e `inicio + 12 semanas`), `test_reprodutivel` (mesma semente → arquivos iguais), `test_todas_as_notas_antes_dos_encontros` (máx. `criado_em` < mín. `inicio`).
- [ ] **Step 2:** FAIL.
- [ ] **Step 3:** Implementar: pares sorteados uniformemente entre usuários (o encontro **não** depende do gosto); `pulseira_id` = `pl-` + número do usuário.
- [ ] **Step 4:** Testes PASS; `python -m opinion.gerar_bootstrap` gera ~25 mil encontros; `python -m opinion.carregar_historico_app` carrega no SQLite sem erro.
- [ ] **Step 5:** Sem commit.

### Task 4: Pipeline de perfis

**Files:**
- Create: `src/opinion/pipeline/perfis.py`
- Rewrite: `src/opinion/pipeline/executar.py`, `config/pipeline.yaml`; Modify: `src/opinion/pipeline/ingestao.py` (`TABELAS = ("encontros", "avaliacoes", "obras", "usuarios", "status")`)
- Test: `tests/test_perfis.py`

**Interfaces:**
- Produces:
  - `perfil_generos(avaliacoes: pd.DataFrame, obras: pd.DataFrame, ate: pd.Timestamp | None = None, nota_curtida: int = 4) -> pd.DataFrame` — índice `usuario_id`, 18 colunas (`GENEROS`), linhas somam 1; usa notas ≥ `nota_curtida`, cai para ≥ 3 se vazio; usuário sem nenhuma nota válida fica fora. Cada filme reparte peso 1 entre seus gêneros.
  - `dividir_usuarios(usuarios: list[str], fracoes=(0.70, 0.15, 0.15), semente=7) -> dict[str, str]` (usuário → `treino|validacao|teste`).
  - `executar.rodar_tudo(fonte="banco"|"arquivos") -> dict` grava `data/processed/perfis.parquet` (perfil + coluna `split`) e `data/processed/metadados.json`. Etapas: `etapa_ingestao`, `etapa_perfis`.
- `config/pipeline.yaml`: `perfis: {nota_curtida: 4}`, `split: {fracoes: [0.70, 0.15, 0.15], semente: 7}`.

- [ ] **Step 1:** Testes: `test_perfil_soma_um`, `test_filme_reparte_peso` (filme `Action|Comedy` nota 5 → 0,5/0,5), `test_so_o_passado` (nota com `criado_em >= ate` não entra; perfil igual ao calculado apagando o futuro), `test_cai_para_nota_3`, `test_sem_notas_fica_fora`, `test_split_sem_sobreposicao_e_proporcoes` (±1 usuário).
- [ ] **Step 2:** FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** PASS; `python -m opinion.pipeline.executar --fonte arquivos` gera `perfis.parquet` com ~6.040 linhas.
- [ ] **Step 5:** Sem commit.

### Task 5: Agrupadores

**Files:**
- Create: `src/opinion/modelo/agrupamento.py`, `tests/test_agrupamento.py`

**Interfaces:**
- Produces: `class Agrupador` com `__init__(tipo: str, k: int, tau: float = 0.05, semente: int = 7, **params)`, `fit(X: np.ndarray) -> Agrupador`, `tribos(X) -> np.ndarray[int]`, `pertenca(X) -> np.ndarray (n, k)` (linhas somam 1), `centros_: np.ndarray (k, 18)`, `wcss(X) -> float`.
  - `tipo="kmeans"`: `KMeans(n_init=10)`; pertença = softmax(−d²/τ).
  - `tipo="hierarquico"`: `AgglomerativeClustering(linkage="ward")` no `fit`; `centros_` = média de cada tribo; `tribos/pertenca` de usuários novos pelo centro mais próximo e a mesma softmax.
  - `tipo="gmm"`: `GaussianMixture(covariance_type=params.get("covariance_type","diag"))`; pertença = `predict_proba`.

- [ ] **Step 1:** Testes com 3 nuvens sintéticas bem separadas (18 dimensões, semente fixa): para os três tipos, `test_recupera_tres_grupos` (ARI ≥ 0,95 com k = 3), `test_pertenca_soma_um`, `test_usuario_novo_sem_refit` (ponto perto de um centro → aquela tribo), `test_wcss_cai_com_k` (k = 2 > k = 3 para kmeans).
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** PASS. **Step 5:** Sem commit.

### Task 6: Compatibilidade, régua e nível

**Files:**
- Create: `src/opinion/modelo/compatibilidade.py`, `tests/test_compatibilidade.py`

**Interfaces:**
- Produces:
  - `sobreposicao(pa: np.ndarray, pb: np.ndarray) -> float` = Σ min.
  - `caminhos(perfil_a: pd.Series, perfil_b: pd.Series, top: int = 3) -> tuple[float, list[dict]]` = cosseno + `[{"genero", "forca"}]` (forca = perfil_a × perfil_b, maiores primeiro).
  - `nota_bruta(sobrep: float, cam: float, alfa: float) -> float`.
  - `class Regua`: `ajustar(notas: np.ndarray) -> Regua` (101 quantis), `percentil(nota: float) -> int` (0–100, `np.searchsorted`).
  - `nivel(percentil: int, cortes: dict) -> str` com `cortes={"periferico_leve": 70, "periferico_perceptivel": 90}`.

- [ ] **Step 1:** Testes: `test_mesmo_perfil_e_maximo` (sobreposição 1, cosseno 1), `test_perfis_disjuntos_zero`, `test_generos_que_conectam` (Sci-Fi forte nos dois → primeiro da lista), `test_regua_percentis` (notas 0..99 → `percentil(49.5) == 50`, mínimo 0, acima do máximo 100), `test_nivel_cortes` (69 → `nenhum`, 70 → `periferico_leve`, 90 → `periferico_perceptivel`), `test_perfil_zero_nao_divide` (vetor zero → cosseno 0, sem warning).
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** PASS. **Step 5:** Sem commit.

### Task 7: Métricas, experimentos (MLflow) e modelo de produção

**Files:**
- Create: `src/opinion/modelo/metricas.py`, `src/opinion/modelo/experimentos.py`, `src/opinion/modelo/producao.py`, `tests/test_metricas.py`, `tests/test_producao.py`
- Rewrite: `config/modelo.yaml`

**Interfaces:**
- Consumes: Tarefas 4–6.
- Produces:
  - `metricas.internas(X, agrupador) -> dict` (`wcss`, `silhueta` — amostra de 3.000 —, `davies_bouldin`, `calinski_harabasz`, `menor_tribo`).
  - `metricas.estabilidade(X, tipo, params, folds=5, semente=7) -> list[float]` (ARI entre o agrupamento de cada fold e o do conjunto completo, avaliado num conjunto fixo de referência).
  - `metricas.gosto_futuro(avaliacoes, obras, usuarios, modelo, fracao_passado=0.7, n_pares=20000, semente=7) -> pd.DataFrame` — perfil com os primeiros 70% das notas de cada usuário (por data); para pares com filmes avaliados pelos dois **depois**, `concordancia = 1 − |Δnota|/4` média; devolve `percentil` e `concordancia` por par.
  - `experimentos.py` CLI: `python -m opinion.modelo.experimentos baseline|comparar|otimizar` → experimentos MLflow `opinion-agrupamento-baseline` (K-means, k = 2…15, métricas por k e gráficos cotovelo/silhueta/Davies-Bouldin), `-comparacao` (os 3 tipos no melhor k de cada, + estabilidade), `-otimizacao` (Optuna TPE, `n_trials` do YAML, objetivo = silhueta na validação com `menor_tribo ≥ 0,03`; espaço: k 2–15, τ 0,01–0,5 log, `covariance_type` p/ GMM); grava `data/processed/resultados_modelo.json` (consumido por `/modelo`).
  - `producao.treinar_producao(registrar: bool = True) -> dict` → escolhe o melhor tipo/params pela otimização, ajusta no treino, escolhe α ∈ {0; 0,25; 0,5; 0,75; 1} pela maior correlação de Spearman percentil × concordância na **validação**, ajusta a `Regua` com `n_pares_regua` pares do treino, confirma os cortes (curva concordância × % sinalizada na validação; mantém 70/90 se o ganho for monótono, senão registra a curva e o motivo), mede o teste uma vez e registra `opinion-agrupamento@producao` (pyfunc com agrupador, régua, alfa, cortes, ordem dos gêneros). CLI `python -m opinion.modelo.producao [--sem-registro]`.
  - `producao.carregar() -> ModeloCompatibilidade` com `comparar(perfil_a: pd.Series, perfil_b: pd.Series) -> dict` (`compatibilidade`, `nivel`, `generos_conexao`, `tribo_a`, `tribo_b`, `caminhos`, `cortes`).
- `config/modelo.yaml`: `mlflow` (tracking `sqlite:///mlruns/mlflow.db`, nomes acima, `modelo_registrado: opinion-agrupamento`, `alias: producao`), `k: {min: 2, max: 15}`, `tau_padrao: 0.05`, `menor_tribo: 0.03`, `optuna: {n_trials: 40, semente: 7}`, `regua: {n_pares: 100000}`, `cortes: {periferico_leve: 70, periferico_perceptivel: 90}`, `alfas: [0, 0.25, 0.5, 0.75, 1]`.

- [ ] **Step 1:** Testes: `test_internas_chaves` (5 chaves, silhueta em [−1, 1]), `test_estabilidade_alta_em_grupos_claros` (média ≥ 0,9 nas nuvens sintéticas), `test_gosto_futuro_so_notas_posteriores` (nenhum filme do passado entra na concordância), `test_producao_mini` (mini-dataset sintético, `registrar=False`, devolve `teste` com `silhueta` e `spearman`, e `comparar` dá 100 para o mesmo usuário contra ele mesmo).
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** PASS; rodar os três experimentos e `python -m opinion.modelo.producao`; conferir no MLflow (`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`) os 3 experimentos e o modelo registrado.
- [ ] **Step 5:** Sem commit.

### Task 8: Inferência, consumidor MQTT e API

**Files:**
- Rewrite: `src/opinion/inferencia.py`, `src/opinion/indicadores.py`, `api/main.py`
- Modify: `src/opinion/inferencia_mqtt.py` (assina `proximidade` em vez de `encontro`), `src/opinion/db.py` (tabela `inferencias`: `encontro_id`, `pulseira_id`, `usuario_a`, `usuario_b`, `inicio`, `local`, `compatibilidade`, `nivel`, `generos`, `latencia_ms`, `enviado`, `origem`, `criado_em`)
- Test: `tests/test_api.py`, `tests/test_inferencia_mqtt.py`

**Interfaces:**
- Consumes: `producao.carregar`, `perfis.perfil_generos`, `pipeline.ingestao.carregar_do_banco/carregar_de_arquivos`.
- Produces:
  - `Inferencia.compatibilidade(usuario_a: str, usuario_b: str, instante: pd.Timestamp | None = None) -> dict` no formato do JSON da seção 10 da especificação do dashboard (`usuario_a`, `usuario_b`, `compatibilidade`, `nivel` em `nada|luz_suave|vibra` na API, `generos_conexao`, `tribo_a`, `tribo_b`, `perfil_a`, `perfil_b`, `caminhos`, `cortes`); levanta `SemPerfil` e `ModeloIndisponivel`.
  - Rotas: `GET /saude`, `POST /compatibilidade`, `GET /encontros/recentes`, `GET /usuarios/{id}`, `GET /tribos`, `GET /mapa?amostra=2000` (PCA 2D), `GET /modelo` (lê `resultados_modelo.json` + versão), `GET /dados/resumo`, `GET /indicadores`.
  - Consumidor: para cada `proximidade` válida, calcula com perfis até `inicio`, grava em `inferencias` e publica `feedback` com o nível do contrato (`nenhum|periferico_leve|periferico_perceptivel`); pula quem está em modo `pausado`.
  - `indicadores.calcular(...) -> dict`: `encontros_total`, `encontros_por_minuto` (série), `pct_por_nivel`, `compatibilidade_media`, `latencia_media_ms`, `mensagens_invalidas`.

- [ ] **Step 1:** Testes (TestClient + modelo treinado no mini-dataset via fixture): `test_compatibilidade_formato` (todas as chaves; `0 <= compatibilidade <= 100`; `nivel in {"nada","luz_suave","vibra"}`), `test_mesma_pessoa_422`, `test_usuario_inexistente_404`, `test_sem_modelo_503_e_saude_200`, `test_tribos_e_mapa` (tamanhos somam o nº de usuários; mapa com `x, y, tribo`), `test_consumidor_publica_feedback` (payload de `proximidade` → mensagem de `feedback` com nível do contrato e linha em `inferencias`), `test_consumidor_usuario_sem_perfil_manda_nenhum`.
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** PASS; `uvicorn api.main:app --port 8000` e `POST /compatibilidade` com dois usuários reais responde no formato.
- [ ] **Step 5:** Sem commit.

### Task 9: DAG, dashboard provisório e Docker

**Files:**
- Rewrite: `dags/opinion_pipeline.py` (tarefas `ingestao → perfis → treino_producao`), `app/dashboard.py` (provisório, uma página: status de `/saude`, formulário de par chamando `POST /compatibilidade`, tabela de `/encontros/recentes`; o dashboard definitivo é da outra equipe)
- Modify: `docker-compose.yml` (`carga`: `python -m opinion.fontes.movielens && python -m opinion.gerar_bootstrap --pular-se-existir && python -m opinion.carregar_historico_app`; remover dependências de serviços/arquivos apagados), `api/README.md`, `app/README.md`, `embedded/README.md`

**Interfaces:**
- Consumes: Tarefas 2–8.

- [ ] **Step 1:** `airflow dags test opinion_pipeline` (ou o teste de importação da DAG em `tests/test_estrutura.py`: `import dags.opinion_pipeline` sem erro) → FAIL antes da mudança.
- [ ] **Step 2:** Implementar.
- [ ] **Step 3:** `docker compose up --build` do zero (`docker compose down -v` antes): `carga` e `pulseira-replay` terminam com `Exited (0)`; a DAG registra `opinion-agrupamento@producao`; `curl http://localhost:8000/modelo` responde 200; `docker compose logs inferencia` mostra feedbacks; `http://localhost:8501` mostra o par simulado.
- [ ] **Step 4:** Registrar o resultado (tempo da primeira subida, serviços) para o README.
- [ ] **Step 5:** Sem commit.

### Task 10: Notebook de EDA

**Files:**
- Create: `notebooks/eda_movielens.ipynb` e `notebooks/eda_movielens.html`

**Interfaces:**
- Consumes: `fontes.movielens`, `pipeline.perfis`, `modelo.agrupamento`, `modelo.metricas` (o notebook não reimplementa nada).

- [ ] **Step 1:** Escrever as 6 partes da seção 9 do design (pergunta e fonte; leitura e estatísticas descritivas; qualidade — ausentes, duplicados, ids; ≥ 6 visualizações cada uma com um parágrafo de interpretação; tratamento justificado; cotovelo e silhueta).
- [ ] **Step 2:** `jupyter nbconvert --to notebook --execute --inplace notebooks/eda_movielens.ipynb` sem erro e `jupyter nbconvert --to html notebooks/eda_movielens.ipynb`.
- [ ] **Step 3:** Sem commit.

### Task 11: Documentação e verificação final

**Files:**
- Rewrite: `README.md` (nome, membros, link do Google Sites mantidos; pergunta nova; como rodar: extrair o zip → `docker compose up --build`; local com `requirements-dev.txt`; endereços; resultados), `AGENTS.md` (invariantes do agrupamento), `docs/status.md`, `docs/contexto.md`, `docs/dicionario_dados.md`, `docs/fontes_dados.md` (MovieLens, licença, citação)
- Modify: `docs/decisoes.md` (D-016: troca para agrupamento com MovieLens 1M, por orientação do professor; supervisionado removido), `docs/contrato_mqtt.md` (feedback no `proximidade`; níveis por compatibilidade), `docs/google_sites.md`

- [ ] **Step 1:** Escrever.
- [ ] **Step 2:** Verificação completa: `python -m pytest tests -q` (tudo verde, mostrar a saída), `python -m opinion.pipeline.executar --fonte arquivos`, os três experimentos, `python -m opinion.modelo.producao`, e a subida do Docker da Tarefa 9.
- [ ] **Step 3:** Revisão final comparando com o design (os comandos de commit só saem depois da Tarefa 12).

### Task 12: Relatório SBC com os números finais

Só começa depois da Tarefa 11, com o modelo de produção registrado e os resultados em
`data/processed/resultados_modelo.json` e no MLflow.

**Files:**
- Rewrite: `reports/latex/relatorio_opinion.tex`, `reports/latex/referencias.bib`, `reports/latex/figuras/` (figuras novas geradas a partir do MLflow e do notebook; as antigas saem), `reports/README.md` (de onde vêm os números)
- Regenerate: `reports/relatorio_opinion.pdf`
- Keep sem alteração: `reports/latex/sbc-template.sty`, `reports/latex/sbc.bst` (margens, fontes, espaçamento e colunas do template SBC)

**Interfaces:**
- Consumes: `resultados_modelo.json`, métricas do teste de `producao.treinar_producao`, figuras do notebook (Tarefa 10) e do MLflow (Tarefa 7), resultado da subida do Docker (Tarefa 9).

Seções (cada número citado vem dos arquivos acima, nunca digitado de memória):
1. Introdução: o OpiniON, a pulseira e a pergunta.
2. Dados: MovieLens 1M (fonte, licença, citação), EDA e tratamento com justificativa.
3. Metodologia: perfil por gênero; K-means, hierárquico e GMM; compatibilidade (sobreposição + caminhos) e régua de percentil; divisão 70/15/15 por usuário; escolha do k (WCSS, silhueta, Davies-Bouldin, Calinski-Harabasz); estabilidade em 5 folds; Optuna; prova do gosto futuro; por que Leave-One-Out não se aplica.
4. Resultados: tabela dos 3 modelos, k escolhido, estabilidade, sub e superajuste, cortes 70/90 e a curva, resultado do teste medido uma vez.
5. Arquitetura e MLOps: pulseira virtual → MQTT → ingestão → banco → Airflow → MLflow → API → dashboard, tudo no Docker Compose.
6. Limitações: encontros simulados, dados de 2000–2003, só filmes, compatibilidade de gosto não é garantia de amizade, licença não comercial.
7. Conclusão.

- [ ] **Step 1:** Gerar as figuras (cotovelo, silhueta por k, comparação dos modelos, estabilidade, curva do corte, mapa das tribos, arquitetura) em `reports/latex/figuras/`.
- [ ] **Step 2:** Escrever o `.tex` e as referências (MovieLens/Harper & Konstan 2015, scikit-learn, Optuna, MLflow, especificação da disciplina).
- [ ] **Step 3:** Compilar: `cd reports/latex && pdflatex relatorio_opinion && bibtex relatorio_opinion && pdflatex relatorio_opinion && pdflatex relatorio_opinion` sem erro; mover o PDF para `reports/`.
- [ ] **Step 4:** Conferir cada número do PDF contra `resultados_modelo.json` e o MLflow; conferir que `sbc-template.sty` e `sbc.bst` não mudaram (`git diff --stat reports/latex/sbc-template.sty reports/latex/sbc.bst` vazio).
- [ ] **Step 5:** Listar ao Lucas o que mudou e os comandos `git add -A` / `git commit -m "Agrupamento: replace supervised Last.fm model with MovieLens clustering"` / `git push` para ele rodar.
