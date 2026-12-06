# Fontes de dados

## MovieLens 1M (GroupLens) — usuários, filmes e notas reais

| | |
|---|---|
| **Origem** | https://grouplens.org/datasets/movielens/1m/ (arquivo `ml-1m.zip`, ~6 MB) |
| **Conteúdo** | 6.040 usuários, 3.883 filmes, 1.000.209 notas (1 a 5, com data), 18 gêneros; idade, sexo e profissão dos usuários |
| **Período original** | abril de 2000 a fevereiro de 2003; cada usuário tem pelo menos 20 notas |
| **Licença** | uso de pesquisa com citação; **redistribuição proibida**; uso comercial só com permissão (README do zip) |
| **Citação** | F. Maxwell Harper e Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5(4): 19:1–19:19. https://doi.org/10.1145/2827872 |

Por causa da licença, **nada do MovieLens vai para o Git**: o zip é baixado por cada pessoa, e
`data/externo/`, `data/reais/movielens/` e `data/bootstrap/` estão no `.gitignore` (um teste garante isso).

### Como obter

1. Baixe `https://files.grouplens.org/datasets/movielens/ml-1m.zip` pelo navegador.
2. Extraia em `data/externo/movielens/`; deve existir `data/externo/movielens/ml-1m/ratings.dat`.
3. `python -m opinion.fontes.movielens` (no Docker, o serviço `carga` faz isso sozinho).

### O que o leitor faz (`src/opinion/fontes/movielens.py`)

- Lê `users.dat`, `movies.dat` e `ratings.dat` (separador `::`, latin-1).
- Converte para o esquema do projeto: `usuario_id` = `usr-` + 4 dígitos, `obra_id` = `ml-` + id do filme,
  `midia` = `filme`, `generos` separados por `|`, `popularidade` = notas do filme / notas do filme mais avaliado.
- **Datas:** todas as notas são deslocadas pela mesma constante para que a última caia em
  `fim_das_notas` (`config/fontes.yaml`, 05/07/2026), um dia antes da simulação da pulseira. A ordem e os
  intervalos entre as notas são os originais.
- **Filtros:** nenhum. A base não tem ausentes nem duplicatas (conferido no notebook de EDA); os 177 filmes
  sem nota ficam na tabela e simplesmente não entram nos perfis.
- Grava `data/reais/movielens/{usuarios,obras,avaliacoes}.csv` e `fonte.json` (origem, licença, contagens).

## Encontros da pulseira — simulados

Não existe dataset público de encontros entre pessoas com o gosto delas. Os encontros são **sorteados ao
acaso** entre os usuários do MovieLens (`python -m opinion.gerar_bootstrap`, premissas em
`config/simulacao.yaml`): 300 por dia durante 12 semanas (~25 mil), local, duração e RSSI uniformes.
O sorteio **não olha o gosto**, então a compatibilidade calculada pelo modelo não é "plantada" pelo
simulador. Cada pessoa aparece nas mensagens pelo token rotativo do dia, como na pulseira real.

## Versões anteriores

Amazon Reviews 2023 e HetRec 2011 Last.fm foram usados nas versões supervisionadas do projeto
(decisões D-010 a D-018). Foram removidos na troca para o agrupamento ([D-019](decisoes.md)) e continuam no
histórico do Git.
