"""
Leitor do MovieLens 1M (GroupLens) — usuários, filmes e notas reais.

Converte os arquivos originais (`users.dat`, `movies.dat`, `ratings.dat`, separador `::`, latin-1)
para o esquema do projeto (`usuarios.csv`, `obras.csv`, `avaliacoes.csv`). As datas das notas são
deslocadas por uma constante para terminar em `fim_das_notas` (antes da simulação da pulseira),
preservando a ordem e os intervalos entre elas.

Licença: uso acadêmico com citação; redistribuição proibida, por isso nada disto vai para o Git.
Citação: F. M. Harper e J. A. Konstan (2015). The MovieLens Datasets: History and Context.
ACM TiiS 5(4).

    python -m opinion.fontes.movielens
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from opinion.fontes import CONFIG_FONTES
from opinion.mundo import RAIZ

# Os 18 gêneros do README do MovieLens 1M, na ordem dele.
GENEROS = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama",
           "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War",
           "Western"]

# nomes em português, só para exibição (tribos, dashboard)
GENEROS_PT = {"Action": "Ação", "Adventure": "Aventura", "Animation": "Animação", "Children's": "Infantil",
              "Comedy": "Comédia", "Crime": "Crime", "Documentary": "Documentário", "Drama": "Drama",
              "Fantasy": "Fantasia", "Film-Noir": "Noir", "Horror": "Terror", "Musical": "Musical",
              "Mystery": "Mistério", "Romance": "Romance", "Sci-Fi": "Ficção científica", "Thriller": "Suspense",
              "War": "Guerra", "Western": "Faroeste"}


def _ler(pasta: Path, nome: str, colunas: list[str]) -> pd.DataFrame:
    return pd.read_csv(pasta / nome, sep="::", engine="python", encoding="latin-1", header=None, names=colunas)


def converter(pasta: Path, saida: Path, fim_das_notas: str) -> dict:
    pasta, saida = Path(pasta), Path(saida)
    if not (pasta / "ratings.dat").is_file():
        raise FileNotFoundError(
            f"MovieLens não encontrado em {pasta}. Baixe ml-1m.zip em "
            "https://files.grouplens.org/datasets/movielens/ml-1m.zip e extraia em data/externo/movielens/ "
            "(deve ficar data/externo/movielens/ml-1m/ratings.dat).")
    usuarios = _ler(pasta, "users.dat", ["uid", "sexo", "idade", "profissao", "cep"])
    filmes = _ler(pasta, "movies.dat", ["fid", "titulo", "generos"])
    notas = _ler(pasta, "ratings.dat", ["uid", "fid", "nota", "ts"])

    uid = lambda s: "usr-" + s.astype(str).str.zfill(4)
    u = pd.DataFrame({"usuario_id": uid(usuarios.uid), "idade": usuarios.idade, "sexo": usuarios.sexo,
                      "profissao": usuarios.profissao})
    contagem = notas.fid.value_counts()
    o = pd.DataFrame({"obra_id": "ml-" + filmes.fid.astype(str), "titulo": filmes.titulo, "midia": "filme",
                      "generos": filmes.generos,
                      "popularidade": (filmes.fid.map(contagem).fillna(0) / contagem.max()).round(4)})
    quando = pd.to_datetime(notas.ts, unit="s")
    quando = quando + (pd.Timestamp(fim_das_notas) - quando.max())
    notas = notas.assign(criado_em=quando).sort_values(["criado_em", "uid", "fid"], kind="mergesort")
    a = pd.DataFrame({"avaliacao_id": [f"av-{i:07d}" for i in range(1, len(notas) + 1)],
                      "usuario_id": uid(notas.uid).to_numpy(), "obra_id": ("ml-" + notas.fid.astype(str)).to_numpy(),
                      "nota": notas.nota.to_numpy(),
                      "criado_em": notas.criado_em.dt.strftime("%Y-%m-%dT%H:%M:%S").to_numpy()})

    saida.mkdir(parents=True, exist_ok=True)
    u.to_csv(saida / "usuarios.csv", index=False)
    o.to_csv(saida / "obras.csv", index=False)
    a.to_csv(saida / "avaliacoes.csv", index=False)
    generos = {g for gs in filmes.generos for g in gs.split("|")}
    resumo = {"usuarios": len(u), "obras": len(o), "avaliacoes": len(a), "generos": len(generos)}
    (saida / "fonte.json").write_text(json.dumps({
        "fonte": "MovieLens 1M (GroupLens)", "url": "https://grouplens.org/datasets/movielens/1m/",
        "licenca": "uso acadêmico com citação; redistribuição proibida",
        "citacao": "Harper & Konstan (2015), ACM TiiS 5(4)", "fim_das_notas": fim_das_notas, **resumo},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return resumo


def config() -> dict:
    return yaml.safe_load(CONFIG_FONTES.read_text(encoding="utf-8"))["movielens"]


def main():
    c = config()
    print(converter(RAIZ / c["pasta"], RAIZ / c["saida"], c["fim_das_notas"]))


if __name__ == "__main__":
    main()
