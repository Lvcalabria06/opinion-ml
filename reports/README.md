# reports/ — relatório do projeto

- **[`relatorio_opinion_sbc.docx`](relatorio_opinion_sbc.docx)**: relatório atual (versão de agrupamento,
  06/12/2026), no modelo SBC em Word (`sbc_template.docx`), com o mesmo texto e as mesmas figuras da fonte
  LaTeX.
- [`relatorio_opinion.pdf`](relatorio_opinion.pdf): **desatualizado** (02/12/2026, antes da versão de
  agrupamento). Precisa ser recompilado a partir de `latex/` ou exportado do `.docx`.
- `latex/`: fonte do relatório (`relatorio_opinion.tex`, `referencias.bib`, figuras), com o
  `sbc-template.sty` e o `sbc.bst` originais.

Para gerar de novo:

```bash
cd reports/latex
pdflatex relatorio_opinion && bibtex relatorio_opinion && pdflatex relatorio_opinion && pdflatex relatorio_opinion
mv relatorio_opinion.pdf ..
```

> **Confiram o template.** A especificação exige o template SBC **anexo a ela**. O usado aqui é o
> template SBC clássico (o mesmo do Overleaf "SBC Conferences Template"). Se o anexo for outra
> versão (por exemplo, o modelo SBC 2024 da SOL), troquem o `sbc-template.sty` pelo anexo e
> recompilem: o texto não depende de nada específico desta versão.

Os números do relatório vêm de `data/processed/resultados_modelo.json` (rodada de 06/12/2026), também
resumidos em [`docs/status.md`](../docs/status.md). As figuras são geradas a partir desse arquivo.
