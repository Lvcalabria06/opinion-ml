# Conteúdo do Google Sites — OpiniON

Site: https://sites.google.com/cesar.school/opinion

Texto pronto para colar, organizado por página.

---

## Página 1 — Início

**OpiniON**
*Encontre quem gosta do que você gosta, no lugar onde você já está.*

O OpiniON é uma plataforma social em que as pessoas avaliam filmes, séries, livros, jogos e músicas.
Uma pulseira detecta quando duas pessoas estão perto uma da outra (no cinema, na livraria, no campus
ou numa convenção de jogos) e mostra quão compatíveis são os seus gostos.

Por trás do sinal, um modelo de aprendizado de máquina responde uma pergunta:
**duas pessoas acabaram de se encontrar. Quão compatíveis são os seus gostos de filmes, e em quê?**

[Botões: Relatório (PDF) · Código no GitHub · Painel (demonstração)]

---

## Página 2 — Equipe

**Desenvolvimento (Ciência da Computação)**
- João Pedro — jpsa@cesar.school
- Lucas Calabria — lvc@cesar.school
- Maria Júlia Dantas — mjdma@cesar.school
- Maria Luíza Dantas — mldt@cesar.school

**Design**
- Fábio André Oliveira Lins — faol@cesar.school
- Marcus Vinicius Menezes Barbosa — mvmb@cesar.school
- Pedro Mota — pom2@cesar.school
- Rodrigo Quirino de Mello — rqm@cesar.school

---

## Página 3 — Como funciona

1. **A pulseira percebe a proximidade.** Ela anuncia um identificador anônimo que muda todo dia;
   só o servidor sabe quem é quem.
2. **Perfil de gosto.** Cada pessoa vira 18 números: quanto do que ela curtiu é drama, comédia, ação,
   ficção científica etc. Só entram as notas dadas antes do encontro.
3. **Tribos de gosto.** Um modelo de agrupamento (K-means) separa as pessoas em tribos: Drama & Guerra,
   Comédia & Romance e Ação & Ficção científica.
4. **Compatibilidade.** O modelo vê o quanto as duas pessoas estão nas mesmas tribos e diz "vocês são
   mais compatíveis que X% dos pares"; os gêneros em comum explicam em quê se conectam. A partir de 70% a pulseira acende; a partir de 90%, vibra.
   Quem está com a pulseira em pausa não recebe nada.
5. **Aprendizado contínuo.** Todo dia o pipeline no Airflow recalcula os perfis, refaz os experimentos e
   registra o modelo em uso no MLflow.

Tecnologias: MQTT (Mosquitto), PostgreSQL, Apache Airflow, scikit-learn, Optuna, MLflow, FastAPI,
Streamlit e Docker Compose.

---

## Página 4 — Dados

- **Gostos reais:** MovieLens 1M (GroupLens): 6.040 pessoas, 3.883 filmes e 1 milhão de notas de 1 a 5,
  em 18 gêneros. Citação: Harper e Konstan (2015).
- **Encontros simulados:** 12 semanas, cerca de 25 mil encontros sorteados ao acaso entre as pessoas
  (o sorteio não olha o gosto). Ainda não há pulseira física; os testes do protótipo com pessoas vão
  substituir essa parte.
- **Sem olhar para o futuro:** o perfil de um encontro só usa notas anteriores a ele; um teste
  automático garante isso. Idade e sexo não entram no modelo.

---

## Página 5 — Modelo e resultados

Comparamos três modelos de agrupamento, escolhendo o número de tribos pela silhueta e conferindo se as
tribos se repetem quando os dados mudam (estabilidade):

| Modelo | Tribos | Silhueta | Estabilidade |
|---|---|---|---|
| **K-means (em uso)** | 3 | 0,23 | 0,97 |
| Hierárquico | 3 | 0,21 | 0,58 |
| Mistura de gaussianas | 2 | 0,23 | 0,75 |

- O K-means é o mais estável: as mesmas três tribos aparecem em qualquer parte dos dados.
- A otimização (Optuna) achou um agrupamento hierárquico com silhueta maior, mas instável; preferimos
  o estável.
- **Verificação complementar:** agrupamento não tem resposta certa, então o modelo é avaliado pelas
  métricas acima. Como checagem extra de utilidade, vimos se pessoas compatíveis concordam nas notas que
  deram *depois* a filmes em comum. A relação existe, mas é fraca: gosto por gênero não prevê a nota exata
  de cada filme.

---

## Página 6 — Painel

O painel mostra se a solução está no ar, calcula a compatibilidade de duas pessoas escolhidas (com os
gêneros que as conectam e as tribos de cada uma) e lista os encontros que chegam da pulseira com o nível
do sinal.

[Imagem: captura do dashboard em http://localhost:8501 depois do `docker compose up`]

---

## Página 7 — Links

- Código: https://github.com/Lvcalabria06/opinion-ml
- Relatório (PDF, template SBC): `reports/relatorio_opinion.pdf` no repositório
- Como rodar: baixar o MovieLens 1M, `cp .env.example .env && docker compose up --build`
