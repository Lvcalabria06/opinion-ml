#!/bin/sh
# Prepara os dados e inicia os processos na ordem certa (container app, D-021).
# Faz o papel dos serviços carga e pulseira-replay do docker-compose.yml.
set -eu
cd /app
SUP="supervisorctl -c /app/infra/demo/supervisord.conf"
ML=data/externo/movielens

if [ ! -f "$ML/ml-1m/ratings.dat" ]; then
  echo "[preparar] baixando o MovieLens 1M da GroupLens"
  mkdir -p "$ML"
  python -c "import urllib.request; urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', '$ML/ml-1m.zip')"
  python -m zipfile -e "$ML/ml-1m.zip" "$ML/"
  rm -f "$ML/ml-1m.zip"
fi

echo "[preparar] convertendo o MovieLens e carregando o banco"
python -m opinion.fontes.movielens
python -m opinion.gerar_bootstrap --pular-se-existir
python -m opinion.carregar_historico_app

$SUP start ingestao inferencia api dashboard
sleep 8   # a ingestão precisa assinar os tópicos antes do replay

# código 3 = falta histórico no banco; 0 = completo; qualquer outro = erro (o script para)
set +e
python - <<'EOF'
import sys
import pandas as pd
from opinion.db import Banco
from opinion.mundo import PASTA_BOOTSTRAP
esperado = len(pd.read_csv(PASTA_BOOTSTRAP / "pulseira" / "encontros.csv", usecols=["encontro_id"]))
n = Banco().um("SELECT COUNT(*) FROM encontros")[0]
print(f"[preparar] {n:,} de {esperado:,} encontros históricos no banco")
sys.exit(3 if n < esperado else 0)
EOF
falta=$?
set -e
if [ "$falta" -eq 3 ]; then
  echo "[preparar] publicando o histórico pelo MQTT"
  python -m embedded.pulseira_virtual replay
elif [ "$falta" -ne 0 ]; then
  echo "[preparar] erro ao contar os encontros no banco" >&2
  exit 1
fi
python -m opinion.aguardar_ingestao

$SUP start pulseira-ao-vivo
touch data/.historico_pronto
echo "[preparar] pronto: histórico no banco e pulseira ao vivo rodando"
