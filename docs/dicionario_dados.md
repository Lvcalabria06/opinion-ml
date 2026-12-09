# Dicionário de dados

Todos os arquivos abaixo são gerados e ficam fora do Git.

## `data/reais/movielens/` — MovieLens convertido (`python -m opinion.fontes.movielens`)

| Arquivo | Coluna | Descrição |
|---|---|---|
| `usuarios.csv` | `usuario_id` | `usr-0001` … `usr-6040` |
| | `idade` | faixa do MovieLens: 1 (< 18), 18, 25, 35, 45, 50, 56 (56+). Só descrição |
| | `sexo` | `F` ou `M`. Só descrição |
| | `profissao` | código 0–20 do MovieLens. Só descrição |
| `obras.csv` | `obra_id` | `ml-` + id do filme |
| | `titulo` | título com o ano, ex.: `Toy Story (1995)` |
| | `midia` | sempre `filme` |
| | `generos` | gêneros separados por `|`, entre os 18 do MovieLens |
| | `popularidade` | notas do filme / notas do filme mais avaliado (0–1) |
| `avaliacoes.csv` | `avaliacao_id` | `av-0000001`…, em ordem cronológica |
| | `usuario_id`, `obra_id` | chaves acima |
| | `nota` | 1 a 5 |
| | `criado_em` | data/hora da nota, deslocada para terminar em 05/07/2026 |
| `fonte.json` | | origem, licença, citação e contagens |

## `data/bootstrap/` — o que o app e a pulseira teriam (`python -m opinion.gerar_bootstrap`)

| Arquivo | Colunas |
|---|---|
| `historico_app/usuarios.csv` | `usuario_id`, `pulseira_id` (`pl-0001`…), `data_cadastro` (dia da primeira nota) |
| `historico_app/obras.csv`, `avaliacoes.csv` | cópia de `data/reais/movielens/` |
| `pulseira/encontros.csv` | `encontro_id`, `pulseira_id` (quem publica), `usuario_a`, `usuario_b` (tokens do dia), `inicio`, `duracao_s`, `rssi_medio`, `local` |
| `pulseira/status.csv` | `pulseira_id`, `usuario` (token), `modo` (`aberto` ou `discreto`), `ts` |

## Banco operacional (SQLite local ou PostgreSQL no Docker; `src/opinion/db.py`)

| Tabela | Preenchida por | Conteúdo |
|---|---|---|
| `usuarios`, `obras`, `avaliacoes` | `opinion.carregar_historico_app` | histórico do app (colunas acima) |
| `mqtt_mensagens` | ingestão | toda mensagem MQTT bruta, válida ou não, com o motivo da rejeição |
| `encontros`, `status_pulseira`, `interesses` | ingestão | mensagens válidas, com os tokens já traduzidos para usuários |
| `inferencias` | consumidor de inferência | uma linha por encontro: `encontro_id`, `pulseira_id`, `usuario_a`, `usuario_b`, `inicio`, `local`, `compatibilidade` (0–100 ou vazio sem perfil), `nivel` (do contrato), `generos` (separados por `|`), `latencia_ms`, `enviado` (1 se algum feedback saiu), `origem`, `criado_em` |

## `data/staging/` — foto do banco para o pipeline (etapa `ingestao`)

`usuarios`, `encontros`, `avaliacoes`, `obras`, `status` em Parquet, com os usuários já traduzidos, e
`_resumo_ingestao.json` (contagens e período).

## `data/processed/` — pipeline e modelo

| Arquivo | Conteúdo |
|---|---|
| `perfis.parquet` | índice `usuario_id`; 18 colunas (uma por gênero, em inglês, na ordem do MovieLens) com a fração do gênero entre os filmes curtidos (soma 1); coluna `split` (`treino`, `validacao`, `teste`). Só notas anteriores ao primeiro encontro |
| `metadados.json` | usuários com e sem perfil, tamanho de cada split, data limite das notas |
| `resultados_modelo.json` | seções `baseline` (métricas por k), `comparacao` (3 modelos + estabilidade), `otimizacao` (Optuna) e `producao` (τ e α fixos da config, régua, curva dos cortes, teste, tribos). É o que `GET /modelo` devolve |
| `modelo_producao.pkl` | cópia local do modelo de produção (agrupador + régua + α + cortes), usada se o MLflow não responder |

### Perfil de gosto (`src/opinion/pipeline/perfis.py`)

1. Só notas com `criado_em` anterior ao instante.
2. Filmes curtidos: nota ≥ 4 (quem não tem nenhuma usa nota ≥ 3; quem não tem nem isso fica sem perfil).
3. Cada filme reparte peso 1 entre os seus gêneros.
4. Soma por gênero e divide pelo total: proporções que somam 1.

## Campos para o dashboard

- `data/processed/estado_treino_airflow.json`: estado final e data da tarefa de treino de produção do Airflow.
- `resultados_modelo.json`: a comparação inclui `tempo_treino_s` (ajuste do modelo em segundos). A produção inclui `treinado_em`, métricas de `validacao` e `silhueta_por_tribo` (valores individuais ordenados, sem IDs, da validação).

## Deploy para apresentação ([`deploy.md`](deploy.md))

- `data/.historico_pronto`: arquivo vazio criado por `infra/demo/preparar.sh` quando o histórico já está no
  banco e a pulseira ao vivo começou. O healthcheck do container `app` depende dele, e o comando do `app`
  apaga o arquivo a cada subida.
