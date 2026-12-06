# Contrato de mensagens MQTT — pulseira OpiniOn (v1)

Implementa a seção 4.2 do documento do projeto. Código: `src/opinion/contrato.py`.
O protótipo atual implementa este contrato. A integração com a pulseira física depende da equipe de Design.

| Tópico | Direção | QoS | Quando |
|---|---|---|---|
| `opinion/pulseira/{id}/proximidade` | pulseira → backend | 1 | ao detectar o início de um encontro |
| `opinion/pulseira/{id}/encontro` | pulseira → backend | 1 | ao fim de um encontro |
| `opinion/pulseira/{id}/interesse` | pulseira → backend | 1 | usuário toca na pulseira (aceito e gravado; o bootstrap atual não gera) |
| `opinion/pulseira/{id}/status` | pulseira → backend | 1 | usuário troca o modo de descoberta |
| `opinion/pulseira/{id}/feedback` | backend → pulseira | 1 | compatibilidade do par e nível do sinal, logo após a `proximidade` |

`{id}` é o identificador da pulseira (`pl-0001`). O backend sabe de quem é cada pulseira.

## IDs anônimos e rotativos

Os usuários aparecem nas mensagens como `u-` + 10 caracteres, por exemplo `u-3f9a1c2b7e`:

```
token = "u-" + HMAC-SHA256(segredo, "usr-0017|2026-11-03")[:10]
```

O token **muda todo dia**. É isso que uma pulseira anuncia por Bluetooth e o que a outra
pulseira enxerga. Quem capturar as mensagens não descobre quem é a pessoa nem consegue
segui-la de um dia para o outro. Só o backend, que tem o segredo (`OPINION_SEGREDO_TOKEN`),
traduz o token para o usuário.

## `proximidade`

É publicada no início, com `v`, `encontro_id`, `usuario_a`, `usuario_b`, `inicio` e `local`.
O id acompanha a mensagem final de encontro. Se qualquer participante estiver em modo
pausado, o backend suprime o aviso.

## `encontro`

```json
{"v": 1, "encontro_id": "e-001042", "usuario_a": "u-3f9a1c2b7e", "usuario_b": "u-8c01d2e4aa",
 "inicio": "2026-11-03T19:42:10", "duracao_s": 340, "rssi_medio": -61.0, "local": "cinema"}
```

| Campo | Regra |
|---|---|
| `v` | versão do contrato, `1` |
| `encontro_id` | único; reenvio com o mesmo id é ignorado |
| `usuario_a` | token do **dono da pulseira que publicou** (o backend confere) |
| `usuario_b` | token da outra pessoa, diferente de `usuario_a` |
| `inicio` | data/hora local ISO-8601 |
| `duracao_s` | número > 0 |
| `rssi_medio` | intensidade média do sinal, entre -110 e 0 dBm |
| `local` | `convencao_games`, `cinema`, `livraria` ou `campus` |

## `interesse`

```json
{"v": 1, "encontro_id": "e-001042", "usuario": "u-3f9a1c2b7e", "ts": "2026-11-03T19:48:02"}
```

O toque é dado secundário: vai para a EDA, mas não é feature nem label do modelo (seção 4.4).

## `status`

```json
{"v": 1, "usuario": "u-3f9a1c2b7e", "modo": "discreto", "ts": "2026-11-03T08:10:00"}
```

`modo`: `aberto`, `discreto` ou `pausado`. Uma pulseira **pausada não anuncia nem registra
encontros**. O histórico de modos alimenta a taxa de silenciamento (seção 3.2).

## `feedback` (implementado no backend; padrão físico em validação com o Design)

Publicado pelo consumidor de inferência (`python -m opinion.inferencia_mqtt`) assim que chega uma
`proximidade`, para as **duas** pulseiras do par:

```json
{"v": 1, "tipo": "compatibilidade", "encontro_id": "e-live-1a2b3c4d", "nivel": "periferico_perceptivel",
 "padrao": "vibracao", "compatibilidade": 92, "generos": ["Sci-Fi", "Thriller"],
 "mensagem": "Vocês são 92% compatíveis. Conectam-se por Ficção científica e Suspense.", "ts": "2026-12-06T19:57:35"}
```

`compatibilidade` é o percentil do par entre pares sorteados do treino (0–100). `nivel` vem dos cortes
de `config/modelo.yaml`: `periferico_leve` (luz suave) a partir de 70 e `periferico_perceptivel`
(vibra) a partir de 90; abaixo disso, `nenhum` (a mensagem é enviada mesmo assim, e a pulseira não
faz nada). Se um dos dois não tem notas suficientes, `compatibilidade` é `null` e o nível é `nenhum`.
Pulseiras em modo `pausado` não recebem o sinal; a inferência é gravada em `inferencias` de qualquer
forma. Na API e no dashboard os níveis se chamam `nada`, `luz_suave` e `vibra`.

## O que o serviço de ingestão faz com cada mensagem

1. Grava a mensagem bruta em `mqtt_mensagens`, inclusive as rejeitadas, com o motivo.
2. Valida os campos acima.
3. Traduz os tokens para usuários. Token desconhecido é rejeitado.
4. Confere se o token do publicador é do dono da pulseira do tópico.
5. Em `proximidade`, só registra a mensagem: quem calcula e devolve o `feedback` é o consumidor de inferência.
6. Grava `encontro`, `interesse` e `status` nas tabelas operacionais. Reentregas são ignoradas.
