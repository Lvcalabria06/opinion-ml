#!/usr/bin/env bash
# Prepara uma VM Ubuntu (Oracle Always Free, ARM) para o deploy de apresentação (D-021).
set -euo pipefail

# 4 GB de swap como folga para o Airflow e os experimentos
if ! sudo swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

# O Ubuntu da Oracle traz regras de iptables que só liberam a porta 22
for porta in 80 8501 8000 8080 5000; do
  sudo iptables -C INPUT -p tcp --dport "$porta" -j ACCEPT 2>/dev/null \
    || sudo iptables -I INPUT 1 -p tcp --dport "$porta" -j ACCEPT
done
sudo netfilter-persistent save 2>/dev/null || true

# Docker Engine + plugin compose (depois do firewall, para não salvar as regras do Docker junto)
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# ./data é compartilhado entre app e airflow, que rodam com o UID deste usuário
mkdir -p data
sudo chown -R "$(id -u)":0 data
chmod -R g+rwX data

echo "Pronto. Saia e entre de novo no SSH (grupo docker) e siga docs/deploy.md, etapa 3."
