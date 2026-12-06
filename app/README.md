# app/ — dashboard (CC9)

`app/dashboard.py` é um painel **provisório** de uma página. Tudo vem da API (`OPINION_API_URL`, padrão
`http://localhost:8000`); nada é calculado aqui.

1. **Estado da solução** (`/saude`): API, banco e modelo servido.
2. **Aproximar duas pessoas** (`POST /compatibilidade`): percentil (vem da sobreposição das tribos das
   duas pessoas), sinal da pulseira, gêneros que conectam, tribo de cada um e os dois perfis de gosto.
3. **Últimos encontros da pulseira** (`/encontros/recentes`).
4. **Mapa das tribos** (`/mapa`, `/tribos`): cada pessoa como um ponto, colorida pela tribo, com os centros
   das tribos; os 18 gêneros resumidos em 2 eixos (PCA).
5. **Como o modelo foi escolhido** (`/modelo`), em quatro abas, com um glossário das métricas:
   - *Escolha do k*: WCSS, silhueta, Davies-Bouldin e menor tribo do K-means para k de 2 a 15;
   - *Comparação dos 3 modelos*: K-means × hierárquico × GMM (WCSS, silhueta, Davies-Bouldin,
     Calinski-Harabasz, menor tribo e estabilidade ARI), com o melhor de cada métrica destacado;
   - *Otimização (Optuna)*: melhores parâmetros de cada modelo, regra de estabilidade e a silhueta de cada
     tentativa;
   - *Validação*: silhueta no treino, na validação e no teste (superajuste) e, como verificação
     complementar, o gosto futuro (Spearman e concordância futura por sinal da pulseira).

```bash
streamlit run app/dashboard.py            # http://localhost:8501
docker compose up -d --build dashboard    # no Docker, depois de mudar o código do painel
```

O dashboard definitivo (5 telas: Pulseiras ao vivo, Mapa das tribos, Modelo, Dados, Operação) é feito por
outra equipe a partir da
[especificação do dashboard](https://claude.ai/artifact/3oeCT3nMEe9u5hRUWwYCjA), consumindo as rotas de
[`api/README.md`](../api/README.md).
