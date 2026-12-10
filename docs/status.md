# Status do projeto — onde estamos

> **Fonte única do progresso.** Atualize este arquivo sempre que uma entrega mudar de estado
> (feita, em revisão, bloqueada) ou quando uma decisão for tomada. Decisões com justificativa
> vão também para [`decisoes.md`](decisoes.md).

Última atualização: **10/12/2026**. Versão atual: **agrupamento sobre o MovieLens 1M** ([D-019](decisoes.md)).
As versões supervisionadas (Amazon e Last.fm) saíram do código e ficam no histórico do Git.

## Entregas e estado atual

| Entrega | Estado | Referência |
|---|---|---|
| CC1, pulseira virtual, MQTT, ingestão | Implementado; encontros simulados ao acaso entre os usuários do MovieLens | [Contrato MQTT](contrato_mqtt.md) |
| CC2, pipeline (ingestão → perfis) e EDA | Implementado; notebook executado | [`notebooks/eda_movielens.ipynb`](../notebooks/eda_movielens.ipynb) · [Dicionário](dicionario_dados.md) |
| CC3, baseline K-means no MLflow | Implementado | `python -m opinion.modelo.experimentos baseline` |
| CC4, K-means × hierárquico × GMM | Implementado | `... experimentos comparar` |
| CC5, Optuna (TPE) por modelo | Implementado | `... experimentos otimizar` |
| CC6, estabilidade (ARI em 5 folds), treino × validação, gosto futuro | Implementado | `src/opinion/modelo/metricas.py` |
| CC7, consumidor MQTT, feedback às duas pulseiras, API, retreino na DAG | Implementado e testado com dados reais (API) | `src/opinion/inferencia*.py`, `api/` |
| CC8, Docker Compose | Testado de ponta a ponta (ver "Docker" abaixo) | `docker-compose.yml` |
| CC9, dashboard | Cinco telas verificadas no Safari com API e simulação MQTT no Docker Compose | `app/` |
| Relatório SBC | PDF e Word atualizados em 09/12/2026 (dashboard CC9, regra de estabilidade, resumo em 10 linhas) | `reports/` |
| Deploy para apresentação | No ar desde 10/12/2026 numa VM do Azure for Students (`http://opinion-cesar.northcentralus.cloudapp.azure.com`); verificação de ponta a ponta passou | [D-021](decisoes.md) · [D-022](decisoes.md) · [`deploy.md`](deploy.md) |

## Resultados (06/12/2026)

Dados: 6.040 usuários, 6.039 com perfil; split por usuário 4.227 / 906 / 906.

**Escolha do k (K-means, validação):** a silhueta é máxima em k = 3 (0,234); o WCSS não tem cotovelo nítido.
A partir de k = 5 aparece uma tribo com ~2% dos usuários (abaixo do mínimo de 3%).

**Comparação (cada modelo no seu melhor k, validação):**

| Modelo | k | Silhueta | Davies-Bouldin | Calinski-Harabasz | Estabilidade (ARI médio) |
|---|---|---|---|---|---|
| K-means | 3 | 0,234 | 1,36 | 271 | **0,97** |
| Hierárquico (Ward) | 3 | 0,210 | 1,43 | 258 | 0,58 |
| GMM (diag) | 2 | 0,233 | 2,00 | 159 | 0,75 |

**Optuna:** o melhor hierárquico (ligação completa, k = 2) chega a silhueta 0,285, mas é instável (ARI
0,53). Com a regra "estável primeiro" (ARI ≥ 0,8), a produção é o **K-means com k = 3**.

**Produção:** a compatibilidade sai do modelo de agrupamento ([D-020](decisoes.md)): é a sobreposição das
pertenças das duas pessoas às tribos (α = 1, τ = 0,02), em percentil. Tribos: Drama & Guerra (39%), Comédia & Romance (23%), Ação & Ficção científica (38%).
Teste: silhueta 0,235 (treino 0,244, sem sinal de superajuste).

**Verificação complementar do gosto futuro** (agrupamento não tem resposta certa; a avaliação do modelo são
as métricas acima, e esta verificação só olha a utilidade para o produto): a correlação de Spearman entre a compatibilidade e a concordância
futura é **fraca**: −0,014 na validação (1.270 pares) e 0,039 no teste (1.197 pares). No teste, a
concordância média sobe um pouco com o sinal: 0,741 sem sinal (72% dos pares), 0,749 com luz suave (20%) e 0,751
com vibração (8%); na validação, cai no corte 90 (0,741 contra 0,755 em todos os pares). As
duas amostras discordam no sentido: não há relação consistente. Os cortes 70/90 foram
mantidos por decisão de produto (fração de encontros sinalizados), não porque a curva os justifica.
Leitura: perfis por gênero dizem pouco sobre a nota exata que duas pessoas darão ao mesmo filme.

## Validação do CC9 em 07/12/2026

O pipeline, os experimentos e o treino de produção rodaram localmente com MovieLens 1M.
A API devolveu a EDA real e os indicadores avançaram durante a simulação MQTT.
Um encontro de percentil 99 publicou vibração nos dois tópicos de feedback. No Safari,
o painel abriu em Pulseiras ao vivo e atualizou os sinais e a operação a cada 5 s.
O roteiro e a configuração da atualização estão em [app/README.md](../app/README.md).

No Docker Desktop para macOS, uma pilha isolada carregou o MovieLens no PostgreSQL,
reproduziu os 25.200 encontros históricos e treinou o K-means com k = 3 no Airflow.
Operação mostrou sucesso e a data do treino depois do ajuste de leitura do estado do Airflow.
A simulação publicou vibração para as duas pulseiras de um encontro no percentil 96.
Em uma observação no Safari, o estado de vibração nas duas pulseiras apareceu cerca de
3,1 s após o horário do encontro. O modo manual também foi verificado.

## Docker

A subida completa com `docker compose up --build` foi testada em 06/12/2026 (Windows, Docker Desktop com
8 GB): carga e reprodução terminaram com código 0, os 25.200 encontros chegaram ao banco, a DAG rodou com
sucesso em ~6,5 min e registrou `opinion-agrupamento@producao`, a API e o dashboard responderam 200 e o
consumidor calculou ~25,5 mil encontros (latência média 5,6 ms), mandando o sinal às duas pulseiras. Na
primeira tentativa, o servidor do MLflow foi encerrado por falta de memória no meio dos experimentos; ele
passou a rodar com `--workers 1`. Detalhes na seção "Como rodar" do [README](../README.md).

## Pendências

- Deploy: abrir PR da branch `deploy-demo` para a `main` quando o time pedir; desligar e apagar a VM do
  Azure depois da apresentação ([`deploy.md`](deploy.md), "Host usado").
- Confirmar o visual das pulseiras com o protótipo da equipe e definir as métricas do Projeto 6 com Design.
- Possível melhoria a discutir: perfis que diferenciem melhor as pessoas (ex.: ponderar gêneros pela
  raridade) para fortalecer a verificação do gosto futuro.
