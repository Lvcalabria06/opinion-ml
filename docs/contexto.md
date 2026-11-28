# Contexto do projeto — OpiniON, trilha de Machine Learning

Leitura de entrada para quem chega ao projeto (pessoa ou agente). O progresso fica em
[`status.md`](status.md); como rodar fica no [README](../README.md).

## O produto

O **OpiniOn** é uma plataforma social de entretenimento: as pessoas avaliam filmes, séries, livros,
jogos e músicas, seguem umas às outras e interagem pelas reviews. A equipe de **Design** está criando
uma **pulseira** que detecta quando dois usuários ficam perto um do outro (Bluetooth) em lugares como
cinema, livraria, campus e convenção de games.

## A pergunta do modelo

> Dois usuários acabaram de se encontrar. Qual a chance de eles **serem amigos**?

A pulseira recebe um **aviso de afinidade** no início do encontro quando o gosto do par passa do
corte em alguma mídia ([Match por mídia](match_por_midia.md)). No **fim** do encontro, o consumidor
de inferência estima a chance de amizade com o modelo de produção e, acima do limiar, devolve o
sinal à pulseira pelo tópico `feedback` (CC7).

- **Label `conectou`:** 1 se os dois são amigos no Last.fm (`label.tipo: amizade` em
  `config/pipeline.yaml`). A amizade é estática (sem data), então o split é por par de usuários.
  A versão anterior (Amazon) usava interação no app em até 48 h (`label.tipo: interacao_48h`).
- **Público avaliado:** todos os encontros. As features de rede (se já se seguem, número de conexões)
  ficam fora do modelo, porque com o rótulo de amizade elas seriam o próprio rótulo.
- **Modelo de produção:** regressão logística do CC5, recomendada no CC6 e calibrada
  ([`status.md`](status.md)).

## De onde vêm os dados

Não há usuários reais do OpiniON nem pulseira física. Usuários, artistas, escutas e **amizades** vêm do
**HetRec 2011 Last.fm** (1.892 usuários, 12.717 amizades). Os encontros da pulseira são simulados e
**independentes da amizade**. Consequência: as métricas medem o quanto gosto e contexto acompanham a
amizade, não que o encontro a causou. Detalhes em [`fontes_dados.md`](fontes_dados.md).

## Como os dados fluem

```
 gerar_bootstrap ─► data/bootstrap/ ─► carregar_historico_app ─┐
   (simulador)          │                                     ▼
                        └─► pulseira_virtual ─► MQTT ─► ingestao ─► BANCO (SQLite local / PostgreSQL)
                                                                       │
              Airflow: opinion_pipeline                                ▼
   ingestao ─┬─ compatibilidade ─┐
             ├─ features ────────┼─ preparacao ─► data/processed/dataset_modelo.parquet ─► CC3 (modelo)
             └─ label ───────────┘
```

| Camada | Código | Documento |
|---|---|---|
| Simulador e premissas | `src/opinion/gerar_bootstrap.py`, `src/opinion/mundo.py`, `config/simulacao.yaml` | [`validacao_simulacao.md`](validacao_simulacao.md) |
| Contrato da pulseira | `src/opinion/contrato.py`, `embedded/pulseira_virtual.py` | [`contrato_mqtt.md`](contrato_mqtt.md) |
| Ingestão e banco | `src/opinion/ingestao.py`, `src/opinion/db.py`, `src/opinion/carregar_historico_app.py` | [`contrato_mqtt.md`](contrato_mqtt.md) |
| Pipeline (CC2) | `src/opinion/pipeline/`, `dags/opinion_pipeline.py`, `config/pipeline.yaml` | [`dicionario_dados.md`](dicionario_dados.md) |
| Análise | `notebooks/eda_encontros.ipynb`, `src/opinion/validacao_simulacao.py` | [`validacao_simulacao.md`](validacao_simulacao.md) |

## Requisitos por sprint

O curso pede entregas de Ciência da Computação (CC) a cada sprint.

| Sprint | Requisito | Resumo |
|---|---|---|
| 1 | CC1 | dados simulados, pulseira virtual via MQTT, ingestão, banco, **Checkpoint 1** |
| 2 | CC2 | pipeline no Airflow, EDA, validação da simulação, sessão com o Design |
| 3 (S12) | CC3 | baseline explicável (Regressão Logística ou Árvore de Decisão) no **MLflow**, split temporal, comparação com a regra simples, **Checkpoint 2** |
| 4 | CC4 | comparação de quatro famílias em recortes por mídia |
| 5 | CC5 | otimização de hiperparâmetros (Optuna) e calibração |
| 6 | CC6 | validação cruzada agrupada por par, estabilidade, overfitting e janela temporal |
| 7 | CC7 | modelo integrado: consumidor MQTT, sinal de volta à pulseira, API de inferência, retreino na DAG |
| 8 | CC8 | Docker Compose com a solução completa (MLflow, API, dashboard) |
| 9 | CC9 | dashboard com tempo real, métricas e indicadores |

Semana 16: testes do protótipo do Design com pessoas reais; os encontros reais entram pelo mesmo MQTT
e pelo mesmo pipeline.

## Pessoas e papéis

- **Lucas Calabria:** fez as Sprints 1 e 2 (dono do repositório).
- **Equipe de ML (CC):** assume a partir da Sprint 3, incluindo a troca para datasets reais.
- **Design:** pulseira física, personas, padrões de sinal, testes com usuários.
- **Diego (professor):** avalia as entregas; pediu dados reais em vez de inventados.

## Glossário

| Termo | Significado |
|---|---|
| encontro | proximidade detectada pela pulseira; ao fim, registra duração e RSSI médio |
| conexão / `conectou` | os dois são amigos no Last.fm (versão Amazon: interação no app em até 48 h) |
| desconhecidos | encontro em que nenhum dos dois segue o outro (`algum_segue == 0`); público da versão Amazon |
| regra simples | ordenar encontros pelo score da mídia no respectivo recorte de treino |
| aviso por categoria | sinal da pulseira decidido pelo score e pelo match de cada mídia no início da proximidade |
| bootstrap | o dataset inicial em `data/bootstrap/`, hoje gerado pelo simulador |
| verdade da simulação | variáveis ocultas em `data/bootstrap/verdade_simulacao_NAO_USAR_COMO_FEATURE/`, só para validação |
| purga | remoção dos encontros do fim do treino cujo label só seria conhecido na validação |
| `par_id` | os dois usuários em ordem alfabética; grupo do k-fold |
| token rotativo | ID anônimo `u-…` que a pulseira anuncia; muda todo dia, só o backend traduz |
| seção X.Y | seção do documento do projeto (fora deste repositório) |
