# mlruns/ — MLflow

Tudo o que o MLflow grava fica aqui:

- `mlflow.db`: banco (SQLite) com experimentos, runs, parâmetros, métricas e o Model Registry;
- `<id do experimento>/…`: artefatos de cada run (gráficos, `resumo.json`, o modelo de produção).

| Experimento | Gerado por | Conteúdo |
|---|---|---|
| `opinion-agrupamento-baseline` | `python -m opinion.modelo.experimentos baseline` | K-means com k de 2 a 15 (WCSS, silhueta, Davies-Bouldin, Calinski-Harabasz) |
| `opinion-agrupamento-comparacao` | `... experimentos comparar` | K-means × hierárquico × GMM no melhor k, com estabilidade (ARI) |
| `opinion-agrupamento-otimizacao` | `... experimentos otimizar` e `python -m opinion.modelo.producao` | Optuna por modelo; run `producao` com o modelo `opinion-agrupamento@producao` |

O conteúdo **não vai para o Git** (são arquivos binários e grandes, e cada pessoa gera os seus
rodando os comandos acima). Só este README é versionado. O endereço do banco está em
`config/modelo.yaml` (`tracking_uri: sqlite:///mlruns/mlflow.db`); os comandos rodam da raiz do repositório.
Experimentos de versões antigas (Amazon, Last.fm) que ainda estejam no seu banco local podem ser
ignorados ou apagados.

Para abrir a interface:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db     # http://localhost:5000
```

No Docker Compose, o MLflow é um **servidor** (http://localhost:5000) com banco e artefatos no volume
`mlflow-data`; os serviços usam `MLFLOW_TRACKING_URI=http://mlflow:5000`. Fora do Docker, defina a mesma
variável para apontar para um servidor; sem ela vale o SQLite desta pasta.
