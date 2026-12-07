# api/ — API de compatibilidade (CC7)

FastAPI em `api/main.py`. Diz **quão compatíveis são os gostos de filmes de duas pessoas, e em quê**, com o
modelo de produção `opinion-agrupamento@producao` do MLflow (ou a cópia em `data/processed/modelo_producao.pkl`).
As rotas seguem a seção 10 da especificação do dashboard.

```bash
uvicorn api.main:app --port 8000          # da raiz; documentação interativa em http://localhost:8000/docs
```

| Rota | O que devolve |
|---|---|
| `GET /saude` | API, banco, porta MQTT, atividade de ingestão e inferência, modelo e último resultado de treino no Airflow |
| `POST /compatibilidade` | `{usuario_a, usuario_b, instante?}` → compatibilidade 0–100, nível (`nada`, `luz_suave`, `vibra`), gêneros que conectam, tribo e pertença de cada um, os dois perfis, caminhos e cortes |
| `GET /encontros/recentes?limite=50` | últimos encontros calculados pelo consumidor MQTT, com horário e local. Use `detalhes=false` para ler somente o registro persistido |
| `GET /encontros/{id}` | detalhes de um encontro com o nível registrado e o sinal de cada pulseira, considerando o modo no instante do encontro |
| `GET /compatibilidade/exemplo?tipo=aleatorio\|compativel` | par real de usuários com perfis, escolhido ao acaso ou acima do corte de vibração |
| `GET /usuarios/{id}` | perfil (18 gêneros), tribo, pertença a cada tribo, número de notas, idade e sexo |
| `GET /tribos` | id, nome, cor, tamanho, gêneros principais, perfil médio, idade média e % por sexo |
| `GET /mapa?amostra=2000` | projeção 2D (PCA) dos perfis com a tribo de cada ponto e os centros |
| `GET /modelo` | `resultados_modelo.json`: métricas por k, comparação, estabilidade, Optuna, curva dos cortes, gosto futuro e o modelo servido |
| `GET /dados/resumo` | contagens e distribuições da análise de dados |
| `GET /indicadores` | encontros por minuto, % por nível, compatibilidade média (0–100%), latência média da inferência (ms) e mensagens MQTT rejeitadas. Os níveis são percentuais das inferências (0–100) |

Erros: mesma pessoa nos dois lados → 422; usuário inexistente ou sem notas → 404; sem modelo treinado → 503.

```bash
curl -X POST localhost:8000/compatibilidade -H 'content-type: application/json' \
     -d '{"usuario_a": "usr-0012", "usuario_b": "usr-0345"}'
```

O perfil é calculado por `opinion.inferencia.Inferencia` com a mesma função do pipeline
(`perfil_generos`), só com notas anteriores a `instante` (padrão: agora). Dados e modelo são recarregados
a cada `OPINION_RECARREGAR_S` segundos (padrão 120): um modelo novo registrado pela DAG entra sozinho.
O cálculo automático dos encontros da pulseira fica em `src/opinion/inferencia_mqtt.py`.
