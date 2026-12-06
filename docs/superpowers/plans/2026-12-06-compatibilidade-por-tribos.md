# Compatibilidade pelas tribos — plano de implementação

> **Para agentes:** SUB-SKILL: superpowers:executing-plans (execução na própria sessão), tarefa por tarefa.

**Objetivo:** a % de compatibilidade (e o sinal da pulseira) passa a sair do modelo de agrupamento: a
sobreposição das pertenças das duas pessoas às tribos. Os gêneros que conectam o par continuam vindo do
perfil, só para explicar "em quê".

**Arquitetura:** nada de módulo novo. A fórmula `nota_bruta = α·sobreposição + (1−α)·cosseno` já existe; muda
a forma de escolher τ e α: deixam de ser escolhidos pela verificação do gosto futuro (que agora é só
complementar) e passam a ser fixados em `config/modelo.yaml` por decisão de projeto (α = 1, τ = 0,02).

**Tecnologias:** as mesmas (scikit-learn, MLflow, FastAPI, Streamlit). Nenhuma dependência nova.

**Spec:** `docs/superpowers/specs/2026-12-06-agrupamento-movielens-design.md` (a compatibilidade como
"sobreposição das tribos + caminhos"); esta mudança corrige a escolha de α (D-020).

## Restrições globais

- Trabalho na branch `modelo/compatibilidade-por-tribos`, criada a partir da `main` **depois** que o Lucas
  commitar o trabalho atual. Claude não faz commit nem push; manda os comandos no fim.
- Invariantes do `AGENTS.md` continuam: só o passado, split 70/15/15, só agrupamento, mesmas funções no
  treino e na inferência, demografia fora do modelo, gosto futuro só como verificação complementar.
- Parâmetros em YAML (`config/modelo.yaml`), nunca fixos no código.
- O teste continua medido uma vez, no fim do treino de produção, só para relatar.

## Decisão de τ (por que 0,02)

τ controla o quanto a pessoa pertence a uma tribo só (pertença = softmax(−d²/τ)). Medido nos 6.039 perfis:

| τ | pertença à tribo principal (média) | sobreposição entre pares (10% / 50% / 90%) | leitura |
|---|---|---|---|
| 0,01 | 91% | 0,00 / 0,16 / 0,99 | quase "sim ou não": não gradua os pares |
| **0,02** | **83%** | **0,02 / 0,34 / 0,91** | cada pessoa tem uma tribo clara, e a borda entre tribos é gradual |
| 0,05 | 65% | 0,25 / 0,59 / 0,87 | tribos já se diluem |
| 0,2 | 42% | 0,76 / 0,88 / 0,96 | quase uniforme (33% seria sorteio): tribos sem sentido |

τ = 0,02 é o menor valor que ainda gradua os pares (a sobreposição vai de 0 a 0,9), com a tribo de cada
pessoa clara. É decisão de projeto, registrada em D-020; a Tarefa 2 confere esses números de novo.

## Foco da revisão

1. Par na mesma tribo e no centro dela → % alta; par em tribos diferentes → % baixa (teste na Tarefa 1).
2. Dois pares com a mesma pertença e cossenos diferentes → **mesma %** (prova de que a % vem só das tribos).
3. Muitos pares empatados na sobreposição (perto de 0 ou de 1): a régua precisa continuar dando percentis de
   0 a 100 sem quebrar (`searchsorted` com empates).
4. GMM: a pertença vem de `predict_proba` e τ não se aplica; a produção é K-means, mas o código não pode
   quebrar se o melhor modelo for GMM.
5. Textos com números fixos no dashboard (aba 4) ficam errados depois do retreino: trocar por valores lidos
   de `/modelo`.

---

### Tarefa 0: Branch

- [ ] Lucas commita o trabalho atual na `main` (comandos enviados antes do início).
- [ ] Claude cria a branch: `git switch -c modelo/compatibilidade-por-tribos` e confere `git status` limpo.

### Tarefa 1: τ e α fixos na configuração e no treino de produção

**Arquivos:**
- Modificar: `config/modelo.yaml` (troca `taus` e `alfas` por `compatibilidade: {tau: 0.02, alfa: 1.0}`)
- Modificar: `src/opinion/modelo/producao.py` (`treinar_producao`: usa τ e α da config; sai a busca
  `busca_tau_alfa`; o Spearman da validação e do teste continua calculado e relatado como verificação
  complementar)
- Teste: `tests/test_producao.py`, `tests/test_compatibilidade.py`

**Interfaces:** `treinar_producao(...)` devolve o mesmo resumo, sem a chave `busca_tau_alfa`, com `tau` e
`alfa` iguais aos da config. `ModeloCompatibilidade.comparar` não muda de assinatura.

- [ ] **Passo 1: testes que falham**
  - `test_producao_usa_tau_e_alfa_da_config`: com `cfg["compatibilidade"] = {"tau": 0.02, "alfa": 1.0}`,
    `resumo["tau"] == 0.02`, `resumo["alfa"] == 1.0` e `"busca_tau_alfa" not in resumo`.
  - `test_compatibilidade_vem_so_das_tribos`: com α = 1, dois pares cujas pertenças são iguais mas cujos
    perfis têm cossenos diferentes recebem a mesma `compatibilidade`.
  - `test_mesma_tribo_mais_compativel`: no `modelo_mini`, um par da mesma tribo tem % maior que um par de
    tribos diferentes.
- [ ] **Passo 2:** rodar e ver falhar (`KeyError: 'compatibilidade'` / `busca_tau_alfa` presente).
- [ ] **Passo 3:** implementar.
- [ ] **Passo 4:** `python -m pytest tests -q` → tudo verde.

### Tarefa 2: Retreino e números novos

- [ ] `python -m opinion.modelo.producao` (registra nova versão `opinion-agrupamento@producao` no MLflow
  local e regrava `data/processed/`).
- [ ] Conferir: tribos e métricas de agrupamento **iguais** às de antes (k = 3, silhueta 0,234 / 0,235);
  só mudam percentis, níveis e a verificação complementar.
- [ ] Anotar: Spearman validação e teste, concordância por nível, % de pares em luz suave e vibra.
- [ ] API local: `usr-0012 × usr-0345` responde com a pertença e a nova %.

### Tarefa 3: Dashboard, relatório e documentos

- [ ] `app/dashboard.py`: aba 4 com os números lidos de `/modelo` (sem valores fixos no texto); explicação
  "a % vem da sobreposição das tribos; os gêneros explicam em quê".
- [ ] `docs/decisoes.md`: D-020 (compatibilidade pelas tribos; τ e α fixos por projeto; tabela de τ).
- [ ] `docs/status.md`, `README.md`, `docs/contexto.md`, `docs/google_sites.md`, `AGENTS.md` (se citar α),
  relatório SBC (`reports/latex/`, incluindo a figura `curva_cortes.png`) e a especificação do dashboard.

### Tarefa 4: Verificação e entrega

- [ ] `python -m pytest tests -q`, dashboard sem erro (AppTest) e rotas da API com 200.
- [ ] Docker: `docker compose up -d --build api inferencia dashboard` e disparar a DAG; conferir o novo
  `@producao`.
- [ ] Revisão final por um revisor independente, com o foco da revisão acima.
- [ ] Enviar ao Lucas os comandos de commit e push da branch (sem coautoria) e perguntar: merge, PR, manter
  ou descartar.
