# Contexto do projeto — OpiniON, trilha de Machine Learning

Leitura de entrada para quem chega ao projeto (pessoa ou agente). O progresso fica em
[`status.md`](status.md); como rodar fica no [README](../README.md).

## O produto

O **OpiniOn** é uma plataforma social de entretenimento: as pessoas avaliam filmes, séries, livros,
jogos e músicas e interagem pelas reviews. A equipe de **Design** está criando uma **pulseira** que
detecta quando dois usuários ficam perto um do outro (Bluetooth) em lugares como cinema, livraria,
campus e convenção de games.

## A pergunta do modelo

> Duas pessoas acabaram de se encontrar. **Quão compatíveis são os seus gostos de filmes, e em quê?**

É um problema de **agrupamento**, por orientação do professor ([D-019](decisoes.md)):

1. Cada usuário vira um **perfil de gosto**: a fração de cada um dos 18 gêneros entre os filmes que ele
   curtiu (nota ≥ 4), só com notas anteriores ao encontro.
2. Um agrupamento (K-means, comparado com hierárquico e GMM) separa os perfis em **tribos** de gosto; cada
   pessoa tem uma **pertença** a cada tribo.
3. A **compatibilidade do par** sai do modelo: é o quanto as pertenças das duas pessoas às tribos se
   sobrepõem ([D-020](decisoes.md)). Os **caminhos** pessoa → gênero → pessoa (perfil_A × perfil_B em cada
   gênero) só explicam "em quê": os gêneros de maior força são "os gêneros que conectam".
4. A nota vira **percentil** entre pares sorteados do treino ("mais compatíveis que X% dos pares").
5. A pulseira sinaliza: **≥ 70% luz suave**, **≥ 90% vibra** (tópico `feedback`, para as duas pulseiras).

Agrupamento não tem resposta certa nem "acerto" para medir. O modelo é avaliado pelas métricas de
agrupamento (WCSS, silhueta, Davies-Bouldin, Calinski-Harabasz, estabilidade). Uma **verificação
complementar**, o **gosto futuro**, olha só a utilidade para o produto: com o perfil feito das notas do
passado de cada pessoa, a compatibilidade acompanha o quanto o par concorda nas notas futuras dos filmes que
os dois avaliaram?

## De onde vêm os dados

- **Reais:** usuários, filmes e notas do **MovieLens 1M** ([fontes](fontes_dados.md)).
- **Simulados:** os encontros da pulseira, sorteados ao acaso entre os usuários (não dependem do gosto).

## Como os dados fluem

```
MovieLens 1M ─► fontes.movielens ─► gerar_bootstrap ─► carregar_historico_app ─► banco (usuários, filmes, notas)
                                         │
                                         └─► pulseira virtual ─► MQTT ─► ingestão ─► banco (encontros, status)
                                                    ▲                       │
                                                    │                       └─► consumidor de inferência
                                                    └──────── feedback ◄────────┘  (perfil até o encontro
                                                                                     + modelo @producao)
Airflow (diário): ingestão ─► perfis ─► experimentos (MLflow) ─► treino de produção (registra @producao)
API (FastAPI) lê banco + modelo ─► dashboard
```

## Requisitos por sprint

| Sprint | Requisito | Como o OpiniOn atende hoje |
|---|---|---|
| 1 | CC1 | encontros simulados, pulseira virtual via MQTT, ingestão, banco |
| 2 | CC2 | pipeline no Airflow (ingestão → perfis), EDA no notebook |
| 3 | CC3 | baseline K-means no MLflow (k por cotovelo e silhueta) |
| 4 | CC4 | comparação K-means × hierárquico × GMM |
| 5 | CC5 | otimização com Optuna (TPE) |
| 6 | CC6 | estabilidade em 5 folds (ARI), treino × validação, gosto futuro |
| 7 | CC7 | consumidor MQTT, sinal de volta às pulseiras, API, retreino na DAG |
| 8 | CC8 | Docker Compose com a solução completa |
| 9 | CC9 | dashboard em cinco telas (Pulseiras ao vivo, Mapa das tribos, Modelo, Dados e Operação) |

## Pessoas e papéis

- **Equipe de ML (CC):** João Pedro, Lucas Calabria, Maria Júlia Dantas e Maria Luíza Dantas.
- **Design:** pulseira física, padrões de sinal, testes com usuários.
- **Diego (professor):** avalia as entregas; orientou a troca para agrupamento.

## Glossário

| Termo | Significado |
|---|---|
| perfil de gosto | 18 frações (uma por gênero) que somam 1, dos filmes curtidos antes do instante |
| tribo | grupo do agrupamento; o nome vem dos dois gêneros que mais a distinguem da média |
| pertença | quanto a pessoa está em cada tribo (softmax de −d²/τ no K-means; probabilidade no GMM) |
| caminhos | ligações pessoa → gênero → pessoa; força = perfil_A × perfil_B no gênero |
| régua | 101 quantis da nota bruta em ~100 mil pares do treino; converte a nota em percentil |
| cortes | percentis a partir dos quais a pulseira acende (70) ou vibra (90) |
| gosto futuro | verificação complementar: perfil do passado × concordância nas notas futuras (1 − |Δnota|/4) |
| encontro | proximidade detectada pela pulseira; ao fim, registra duração e RSSI médio |
| bootstrap | o dataset inicial em `data/bootstrap/`: histórico do app + encontros simulados |
| token rotativo | ID anônimo `u-…` que a pulseira anuncia; muda todo dia, só o backend traduz |
