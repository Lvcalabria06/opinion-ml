# Design — OpiniON por agrupamento (MovieLens 1M)

Data: 06/12/2026 · Estado: **aguardando aprovação**

## 1. Intenção

O professor orientou que o problema do OpiniON é de **agrupamento**, não de classificação. A versão
atual prevê amizade real (Last.fm) com modelos supervisionados; ela sai. A nova pergunta:

> **"Duas pessoas acabaram de se encontrar. Quão compatíveis são os seus gostos de filmes, e em quê?"**

A pulseira detecta o encontro; o modelo posiciona as duas pessoas nas "tribos" de gosto, calcula a
compatibilidade (0–100%, em percentil) e os gêneros que as conectam; a pulseira acende ou vibra.

## 2. Objetivos, não objetivos e anti-objetivos

**Objetivos**
- Modelo 100% de agrupamento, avaliado com métricas de agrupamento (WCSS, silhueta, Davies-Bouldin,
  Calinski-Harabasz, estabilidade).
- Atender todos os blocos da especificação (Análise de Dados, Modelagem e Validação, MLOps, Comunicação).
- Tudo dockerizado: `docker compose up --build` sobe a solução inteira (deploy obrigatório).
- Manter a infraestrutura que já funciona: pulseira virtual, MQTT, ingestão, banco, Airflow, MLflow,
  API, serviço do dashboard.
- Projeto mais simples de ler que a versão atual.

**Não objetivos**
- Modelos supervisionados (KNN, Árvore, RF, AdaBoost, MLP): descartados por orientação do professor.
- Implementar o novo dashboard: fica com outra equipe, guiada pela
  [especificação do dashboard](https://claude.ai/artifact/3oeCT3nMEe9u5hRUWwYCjA). Aqui só entregamos a
  API que ele consome.
- Amizade ou outra verdade externa sobre pessoas: não existe no MovieLens e não é exigida.

**Anti-objetivos** (falha mesmo que "funcione")
- Compatibilidade circular apresentada como "acurácia".
- Escolher k, cortes ou modelo olhando o teste.
- Usar notas posteriores ao encontro no perfil (vazamento do futuro).

## 3. Dados

- **Fonte:** MovieLens 1M (GroupLens): 6.040 usuários, ~3.900 filmes, ~1.000.209 notas (1–5), 18
  gêneros, notas de 2000 a 2003, idade, sexo e profissão. Citação: Harper & Konstan (2015).
- **Licença:** conferir o README ao baixar. Se proibir redistribuição, os dados **não** vão para o Git:
  o leitor lê de `data/externo/movielens/ml-1m/` e o Docker monta essa pasta.
- **Leitor:** `src/opinion/fontes/movielens.py` (mesmo papel de `fontes/lastfm.py`) gera
  `usuarios.csv`, `obras.csv`, `avaliacoes.csv` no esquema que o projeto já usa
  (`usuario_id`, `obra_id`, `nota`, `criado_em`, `generos`, …). Idade, sexo e profissão ficam em
  `usuarios.csv` só para EDA e dashboard.
- **Datas:** as notas são deslocadas para o calendário da simulação (como foi feito com a Amazon),
  preservando a ordem.

## 4. Perfil de gosto

Para cada usuário, considerando **só notas anteriores ao instante de referência**:
- filmes "curtidos" = nota ≥ 4;
- cada filme distribui peso 1 entre os seus gêneros (1/n por gênero);
- perfil = proporção de cada um dos 18 gêneros (soma 1). Usuário sem filme curtido: perfil pelas notas
  ≥ 3; se ainda vazio, fica fora do agrupamento e recebe compatibilidade "sem dados".
- Padronização (se usada) dentro do pipeline do modelo, ajustada só no treino.

## 5. Modelos (CC3 a CC5)

| Papel | Modelo | Pertença por tribo |
|---|---|---|
| Baseline | K-means | softmax(−d²/τ) das distâncias aos centros |
| Comparação | Agrupamento hierárquico (Ward) | centros das tribos + a mesma softmax |
| Comparação | GMM (mistura de gaussianas) | probabilidades do próprio modelo |

Usuários novos são posicionados pelo modelo já treinado (sem reagrupar).

## 6. Compatibilidade do par e sinal

- **Sobreposição das tribos:** Σ min(pertença_A, pertença_B).
- **Caminhos usuário → gênero → usuário:** similaridade de cosseno entre os perfis; a contribuição de
  cada gênero (perfil_A × perfil_B) dá os "gêneros que conectam".
- **Nota bruta:** α·sobreposição + (1−α)·caminhos, com α escolhido na validação.
- **Percentil:** a nota vira "mais compatíveis que X% dos pares" usando uma régua de 100 quantis
  calculada sobre ~100 mil pares sorteados do treino. É a compatibilidade mostrada (0–100%).
- **Sinal:** ≥ 70% → `periferico_leve` (luz suave); ≥ 90% → `periferico_perceptivel` (vibra). Os
  cortes partem de 70 e 90 e são confirmados na validação (seção 7). Os níveis já existem no contrato
  MQTT; os nomes `nada/luz_suave/vibra` são só os da API.

## 7. Validação (CC5 e CC6)

- **Holdout por usuário:** treino 70%, validação 15%, teste 15% (semente fixa). Toda escolha (k, τ, α,
  modelo, cortes) usa a validação; o teste é medido uma vez, no fim.
- **Escolha do k:** k = 2…15; WCSS (cotovelo), silhueta, Davies-Bouldin e Calinski-Harabasz; restrição
  de tribo mínima (≥ 3% dos usuários).
- **Estabilidade (k-fold):** 5 folds de usuários; o ARI entre as tribos atribuídas a um conjunto fixo de
  referência mede se os grupos se repetem. Leave-One-Out: não aplicável (justificar no relatório).
- **Sub e superajuste:** silhueta treino × validação por k (k pequeno demais une gostos diferentes; k
  grande demais cria tribos instáveis).
- **Otimização:** Optuna (TPE) por modelo sobre k, τ, tipo de covariância (GMM) e α; objetivo = silhueta
  na validação, respeitando a tribo mínima.
- **Prova do gosto futuro (validação externa, não circular):** perfil com as notas até uma data de
  corte; para pares de usuários, concordância nas notas de filmes que **os dois** avaliaram depois do
  corte. Mede se a compatibilidade prevê concordância (correlação de Spearman e concordância por faixa)
  e escolhe os cortes 70/90 pela curva "ganho de concordância × % de encontros sinalizados".

## 8. MLOps

- **MLflow:** três experimentos (`opinion-agrupamento-baseline`, `-comparacao`, `-otimizacao`) com
  parâmetros, métricas e artefatos (cotovelo, silhueta, centros, régua); modelo de produção registrado
  como `opinion-agrupamento@producao` (agrupamento + régua + cortes).
- **Airflow:** a DAG mantém a estrutura (ingerir → preparar perfis → treinar e registrar).
- **Pulseira e MQTT:** inalterados; o consumidor de inferência devolve o nível no tópico `feedback`.
- **API:** as rotas da seção 10 da especificação do dashboard (`/saude`, `POST /compatibilidade`,
  `/encontros/recentes`, `/usuarios/{id}`, `/tribos`, `/mapa`, `/modelo`, `/dados/resumo`,
  `/indicadores`).
- **Docker:** todos os serviços no `docker-compose.yml`, um comando. Imagens e volumes revisados para o
  MovieLens; a pasta do dataset é montada se ele não puder ir para o Git.

## 9. Notebook (Análise de Dados, 15%)

A especificação pede: leitura da base, EDA em notebook, estatísticas descritivas, tratamento de dados
com justificativa, ≥ 5 visualizações com interpretação e as etapas de preparação. Um notebook novo,
`notebooks/eda_movielens.ipynb` (com versão HTML), substitui o atual, nesta ordem:

1. Pergunta do projeto e fonte dos dados.
2. Leitura e estatísticas descritivas (usuários, filmes, notas, período).
3. Qualidade: ausentes, duplicados, consistência de ids e gêneros.
4. Visualizações com interpretação: notas, notas por usuário, gêneros, demografia, correlação entre
   gêneros, perfis por gênero.
5. Tratamento justificado: filmes curtidos, divisão do peso entre gêneros, normalização, padronização.
6. Do perfil ao agrupamento: cotovelo e silhueta (prévia do que o MLflow registra).

O notebook chama as mesmas funções de `src/` (não reimplementa nada).

## 10. Simplificação e remoções

- Saem os módulos ligados ao problema supervisionado: rótulo (`pipeline/label.py`), treino, comparação,
  otimização e validação supervisionados, checkpoints e validação da simulação de interações, e o que
  servia só ao Last.fm/Amazon. Tudo continua no histórico do Git.
- `config/` passa a ter só o necessário para o agrupamento; `docs/` é atualizado (decisão D-016,
  status, dicionário de dados, fontes, README e `AGENTS.md`, cujos invariantes mudam).
- Testes do projeto: os do supervisionado saem; entram os do leitor, do perfil (incluindo o de
  vazamento do futuro), da compatibilidade e da régua.

## 11. Decisões deixadas para o plano

- Valor de τ inicial, tamanho da amostra da régua e do mapa 2D.
- Deslocamento exato das datas e data de corte do gosto futuro.
- Ordem das tarefas e quais arquivos são reescritos ou removidos.

## 12. Pendências externas

- Download do `ml-1m.zip` e confirmação da licença.
- Confirmação por escrito do professor de que a comparação pode ser só entre modelos de agrupamento.
