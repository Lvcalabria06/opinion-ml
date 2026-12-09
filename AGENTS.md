# AGENTS.md — OpiniON (trilha de Machine Learning)

Modelo que responde: **duas pessoas acabaram de se encontrar; quão compatíveis são os seus gostos de filmes,
e em quê?** A pulseira detecta o encontro, o modelo de **agrupamento** posiciona as duas pessoas em tribos
de gosto, calcula a compatibilidade (0–100%, em percentil) e os gêneros que as conectam, e o nível volta às
duas pulseiras pelo tópico `feedback` (≥ 70 luz suave, ≥ 90 vibra). Projeto acadêmico entregue em sprints
(requisitos CC1 a CC9). Usuários, filmes e notas vêm do MovieLens 1M; os encontros são simulados e a
pulseira é virtual.

## Antes de começar qualquer tarefa

1. Leia [`docs/status.md`](docs/status.md): o que está feito, os resultados e o que falta.
2. Se o projeto for novo para você, leia [`docs/contexto.md`](docs/contexto.md) (produto, pergunta,
   fluxo dos dados, glossário).
3. Confira a branch e o estado do Git antes de editar.

## Regras do projeto (invariantes)

Estas regras protegem a validade do modelo. Uma mudança que quebre alguma está errada, mesmo que as
métricas melhorem.

- **Só o passado:** o perfil de gosto de um encontro usa apenas notas anteriores ao `inicio` dele
  (`perfil_generos(..., ate=inicio)`). Coberto por `tests/test_perfis.py::test_so_o_passado`.
- **Split por usuário:** treino 70%, validação 15%, teste 15% (`config/pipeline.yaml`). k e modelo são
  escolhidos na validação; τ e α são fixos por decisão de projeto ([D-020](docs/decisoes.md)); o teste é medido uma vez, no fim, só para relatar.
- **Só agrupamento:** os modelos são K-means (baseline), hierárquico e GMM, avaliados com WCSS, silhueta,
  Davies-Bouldin, Calinski-Harabasz e estabilidade (ARI). Nada de modelo supervisionado (orientação do
  professor, [D-019](docs/decisoes.md)).
- **Produção estável:** o modelo de produção é o de maior silhueta na validação entre os otimizados com ARI
  médio ≥ 0,8 (`config/modelo.yaml → estabilidade.ari_minimo`). Se nenhum candidato atingir o mínimo, o
  treino falha com `ModeloInstavel` sem gravar nem registrar nada; não há volta automática para um modelo anterior.
- **Avaliação de agrupamento:** agrupamento não tem resposta certa; o modelo é avaliado pelas métricas de
  agrupamento (WCSS, silhueta, Davies-Bouldin, Calinski-Harabasz, estabilidade, treino × validação × teste).
  O gosto futuro (perfil com as notas do passado × concordância nas notas futuras dos filmes que os dois
  avaliaram) é só uma **verificação complementar** de utilidade para o produto. Nunca apresente a
  compatibilidade como "acurácia" nem o gosto futuro como prova de acerto.
- **Demografia fora do modelo:** idade, sexo e profissão só descrevem as tribos; nunca entram no perfil.
- **Mesmas funções no treino e na inferência:** a API e o consumidor MQTT usam
  `opinion.pipeline.perfis.perfil_generos` e o modelo de `opinion.modelo.producao`; nunca reimplemente o
  perfil ou a compatibilidade só para a inferência.
- **Honestidade sobre os dados:** os encontros são simulados ao acaso (não dependem do gosto); só as notas
  são reais. Relate a força real da verificação do gosto futuro, mesmo quando ela é fraca.
- **Dados externos têm fonte e licença:** o MovieLens proíbe redistribuição; ele e tudo o que deriva dele
  (`data/externo/`, `data/reais/movielens/`, `data/bootstrap/`) ficam fora do Git
  (`tests/test_estrutura.py::test_dados_do_movielens_nao_vao_para_o_git`).

## Convenções

- Código, nomes, mensagens e docs em **português**; mensagens de commit em inglês (sem acento em
  identificadores: `encontros`, `compatibilidade`, `perfil_generos`).
- Premissas e parâmetros ficam em YAML em `config/`, nunca fixos no código.
- Cada etapa do pipeline é uma função em `src/opinion/pipeline/` chamada tanto pela DAG quanto por
  `python -m opinion.pipeline.executar`; mantenha as duas formas funcionando.
- Gerados não vão para o Git: `data/staging/`, `data/processed/`, `data/opinion.db`, `data/bootstrap/`,
  `data/reais/movielens/`, `.env` (ver `.gitignore`).
- Commits por entrega, prefixo curto + resumo em inglês, como `CC4: compare clustering models`. Sem
  coautoria de IA.

## Verificar o trabalho

```bash
pip install -r requirements-dev.txt && cp .env.example .env         # uma vez
# MovieLens: extraia ml-1m.zip em data/externo/movielens/  (fica data/externo/movielens/ml-1m/ratings.dat)
python -m pytest tests -q                                           # tudo verde
python -m opinion.fontes.movielens                                  # data/reais/movielens/
python -m opinion.gerar_bootstrap                                   # encontros simulados
python -m opinion.pipeline.executar --fonte arquivos                # data/processed/perfis.parquet
python -m opinion.modelo.experimentos tudo                          # baseline, comparação, Optuna → MLflow
python -m opinion.modelo.producao                                   # registra opinion-agrupamento@producao
```

O roteiro completo (Docker, MQTT, API, dashboard) e as saídas esperadas estão no [README](README.md).

## Ao terminar uma tarefa

- Atualize [`docs/status.md`](docs/status.md) (estado e data) e o [README](README.md) se o jeito de rodar mudou.
- Decisão que muda o que se constrói vai para [`docs/decisoes.md`](docs/decisoes.md).
- Coluna ou arquivo de dados novo vai para [`docs/dicionario_dados.md`](docs/dicionario_dados.md).

## Mapa da documentação

| Arquivo | Leia quando |
|---|---|
| [`docs/status.md`](docs/status.md) | sempre, antes de começar |
| [`docs/contexto.md`](docs/contexto.md) | primeira vez no projeto |
| [`docs/decisoes.md`](docs/decisoes.md) | for mudar algo que parece arbitrário (split, k, cortes, régua) |
| [`docs/dicionario_dados.md`](docs/dicionario_dados.md) | mexer em dados, perfis ou resultados do modelo |
| [`docs/contrato_mqtt.md`](docs/contrato_mqtt.md) | mexer na pulseira virtual, na ingestão ou falar com o Design |
| [`docs/deploy.md`](docs/deploy.md) | for subir ou mexer no deploy para apresentação (`docker-compose.demo.yml`, `infra/demo/`) |
| [`docs/fontes_dados.md`](docs/fontes_dados.md) | mexer no MovieLens ou baixar dados externos |
| [`notebooks/eda_movielens.ipynb`](notebooks/eda_movielens.ipynb) | entender os dados e o tratamento |
| [`api/README.md`](api/README.md) · [`app/README.md`](app/README.md) | mexer na API, no consumidor de inferência ou no dashboard |
