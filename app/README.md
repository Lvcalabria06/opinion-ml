# Dashboard OpiniOn (CC9)

Abra http://localhost:8501 depois de subir a solução pelo [roteiro do projeto](../README.md#como-rodar).
O painel consulta a API definida por `OPINION_API_URL` (padrão local `http://localhost:8000`).

| Tela | O que conferir |
|---|---|
| Pulseiras ao vivo | No modo Automático, veja o encontro mais recente e os sinais A/B. No Manual, busque dois IDs e clique em Aproximar ou use os atalhos. |
| Mapa das tribos | Filtre as tribos, passe o mouse nos pontos e destaque até dois usuários. O par da tela de pulseiras aparece selecionado ao abrir o mapa. |
| Modelo | Confira escolha de k, comparação, estabilidade, Optuna, cortes e a verificação complementar do gosto futuro. |
| Dados | Veja volumes, período, seis gráficos da EDA e as decisões de preparação. |
| Operação | Acompanhe status, volume por minuto, níveis, latência e mensagens rejeitadas. |

```bash
docker compose up --build
# Com a API já rodando localmente:
streamlit run app/dashboard.py
```

Pulseiras, Operação e status lateral consultam a API a cada 5 s. Ajuste
`OPINION_DASHBOARD_ATUALIZACAO_S` para um inteiro de 5 a 10 no ambiente do dashboard
(ou no `.env` ao usar Compose). O modo manual mostra uma prévia do sinal. No modo automático,
a animação começa quando o painel recebe um novo encontro. O consumidor publica o mesmo nível
para as duas pulseiras habilitadas e o painel deixa parada a que estava em modo pausado.
As animações respeitam a preferência de movimento reduzido do navegador.

No monitoramento, MQTT indica se a porta do broker está acessível. Ingestão e inferência
indicam atividade observada nos últimos 120 s. Os indicadores separam encontros concluídos
de inferências de proximidade. A latência é o tempo de cálculo da inferência em milissegundos.
A lista de rejeições vem da ingestão e as falhas de consulta à API aparecem durante a sessão.
O resultado do treino no Airflow aparece depois que a tarefa de produção termina com sucesso ou falha.
