# R3 — Cérebro e conhecimento

Data: 2026-11-12. Etapa R3 do North Star (§10). Objetivo: a conversa deixa de ser "estranha" e o
Echo passa a saber quem é o Alexandre. Medir antes de mudar: baseline em
`evals/results/conversation/r3_baseline_llama3.1-8b_run1|2` (llama3.1:8b).

## Decisões (12/11)
- Perfil-núcleo: rascunho escrito pelo Claude, revisto pelo Alexandre; ficheiro local
  `data/profile/core_profile.md` (fora do git; o repositório é público).
- Memória nova: o Echo **propõe e pede confirmação** ("Queres que guarde isto?"); nunca guarda às
  escondidas.
- Cérebro: comparar 1–2 modelos locais recentes que caibam na GPU ao lado do STT (~7 GB livres)
  e o Claude com orçamento, no mesmo conjunto de avaliação; decide-se pelos números.
- Personalidade: **estilo Jarvis britânico** — educado, ligeiramente formal, humor seco, "Sir"
  muito ocasional em en-GB. **O toque de máquina é desejado**, mas na voz de quem consulta o
  sistema: o Echo fala; o sistema por trás é que está online ("All systems are running smoothly").
  Com moderação, com variação e **só com estado real** (saúde dos componentes), nunca inventado.

- Cérebro (decidido a 12/11, passo 7): **conversa geral → Claude Haiku; llama3.1:8b local como
  reserva**. Comparação em `evals/results/conversation/r3_brains_*` (60 casos): Haiku responde ao
  perguntado 90% contra 68%, not_rude 97% contra 89%, ~0,07 USD por 100 turnos, +0,6 s por turno;
  qwen3.5:9b e qwen3.5:4b não superaram o llama3.1:8b. Documentos do workspace só vão ao Claude
  com pedido explícito sobre esse documento; emails nunca. Chamadas pagas por definição
  (`allow_paid_calls`), com o orçamento de 0,25 USD/dia.

## Baseline (llama3.1:8b, 35 casos, 2 corridas)
| Propriedade | Taxa |
|---|---|
| idioma, 2.ª pessoa | 100% |
| sem estado inventado | 97% (inflacionado: não apanha factos do mundo inventados) |
| não rude | 88–90% |
| sem tiques | 85–88% (en-GB 74–82%) |
| sem pergunta desnecessária | 92% |
| responde ao perguntado | 29–43% (só 7 turnos automáticos) |
Pior área: frases confusas — nunca pede para repetir; inventa reuniões, horas, jantares.

## Passos (por ordem; cada um com testes, eval e bateria verdes)
| # | Passo | Critério |
|---|---|---|
| 1 | **Afinar a avaliação**: detetar factos do mundo inventados; mais casos de "não percebi"; trocar "sem tiques" por "sem repetição" + "estado de sistema só se verificado" | Baseline refeita com as métricas corrigidas |
| 2 | **Frases confusas**: usar a confiança do STT (avg_logprob, no_speech) e sinais do texto para responder "Sorry, I didn't quite catch that — could you say it again?" sem LLM | 0 invenções nos casos confusos |
| 3 | **Perfil-núcleo no composer**: carregar `data/profile/core_profile.md` (sempre presente, curto); classe de privacidade PERSONAL | Respostas usam o perfil quando relevante; eval sem regressões |
| 4 | **Personalidade**: guia de estilo Jarvis no composer (EN e PT); o toque de sistema usa o estado de saúde real (Ollama, STT, TTS, rede) quando o Alexandre pergunta como está o Echo | Sem repetição da mesma frase; 0 estados de sistema inventados; not_rude ≥ 98% |
| 5 | **Limpar memória de ruído**: deixar de gravar links abertos como "preferências"; apagar os existentes (com backup) | Só memória útil |
| 6 | **Memória com confirmação**: detetar factos duradouros, propor, guardar só com "sim"; "o que sabes sobre mim?" e "esquece isso" deterministas | Testes de propor/confirmar/recusar/esquecer |
| 7 | **Comparação de cérebros**: mesmo eval com llama3.1:8b, 1–2 locais recentes e Claude (orçamento, só dados PERSONAL/PUBLIC) | Tabela qualidade/latência/custo; decisão registada **Decidido (12/11):** conversa geral no Claude Haiku, llama3.1:8b como reserva; ver North Star §11 |
| 8 | **Voz e conteúdo longo**: por voz, o Echo resume rascunhos/documentos longos em vez de os ler inteiros; o texto completo fica no ecrã | 1.º som < 2,5 s em respostas com rascunho |

Critério de fecho da R3: passos 1–8 feitos; eval com o cérebro escolhido melhor que a baseline em
todas as propriedades; teste de voz real do Alexandre aprovado.

## Estado a 14/12/2026

| # | Estado | Commits e evidência |
|---|---|---|
| 1 | Feito | `bfb5d8f`. Métricas revistas e baseline reavaliada em duas corridas, com resultados em `evals/results/conversation/r3_step1_comparison.md`. |
| 2 | Não concluído | `4652ac5`, `7867c1c`, `54d6cc3`, `98db31d`. Deteção e pedido de repetição implementados, mas `speech_clarity.enforce` está desligado por omissão. Falta validar a meta de zero invenções nos casos confusos com a proteção ativa. |
| 3 | Não concluído | `93c11b9`, `434d59c`, `63429a2`, `41c5c72`. Perfil integrado e seleção por relevância implementada. A avaliação com o perfil real registou 80% de discrição do perfil e 91% de conformidade de idioma. Falta demonstrar o critério de avaliação sem regressões. |
| 4 | Feito no ensaio dedicado | `cda6a5d`, `4d3bae2`, `efa7730`. O ensaio dedicado registou 100% em `not_rude`, repetição e estado de sistema verificado. O Haiku ficou em 97% em `not_rude` na comparação de cérebros, abaixo dos 98% exigidos para confirmar o resultado na configuração escolhida. |
| 5 | Feito | `557a19c`, `91f8ae2`, `fe19a68`, `fae827f`. Bloqueio de gravação e ferramenta de limpeza integrados. Uma consulta local em modo de leitura encontrou 12 memórias de uso frequente e 11 pedidos antigos num backup de 13/11 e zero candidatos nessas categorias na base atual. |
| 6 | Feito | `6abf76b`, `9e81f06`, `7d29ea8`. Proposta, confirmação, recusa, consulta e esquecimento validados no ensaio de consentimento. |
| 7 | Feito | `ab588b3`, `54383b1`, `991d571`, `2e2c21a`, `04cb383`, `0892418`. Comparação, decisão Haiku com reserva local, privacidade e orçamento integrados. O ficheiro de configuração continua a selecionar o modo local por omissão. |
| 8 | Não concluído | `13a8026`, `639bc43`, `08cc47c`, integrados em `2f8b2f0`. TTS por frases entregue. Faltam o resumo falado de rascunhos/documentos longos e a medição do primeiro som abaixo de 2,5 s nesse fluxo. |

**Fecho da R3 pendente.** Falta cumprir os critérios acima, demonstrar melhoria sobre a
baseline em todas as propriedades com o cérebro escolhido e obter aprovação num teste real
de voz do Alexandre. Na comparação com o Haiku, algumas métricas empataram, incluindo idioma
e estado de sistema verificado. A aprovação da suite de software cobre regressões funcionais.

## Passo 6 — memória com consentimento (13/11)

- `assistant/personal_memory_commands.py` trata pedidos explícitos PT/EN antes do LLM e confirma
  a escrita em PersonalModel citando o facto. "Disso" só usa um turno do utilizador, nunca do Echo.
- Declarações pessoais reconhecidas propõem guardar uma vez por conversa; apenas uma confirmação
  imediata guarda. Recusa, mudança de assunto e CLEAR invalidam a proposta. Não interrompe tasks.
- Fonte, evidência do consentimento e datas ficam na SQLite existente. O perfil-núcleo não é editado.
  Factos guardados entram por relevância no composer, respeitando PRIVATE/OFFLINE.
- Consulta do perfil + factos e esquecimento são determinísticos. O inventário identifica as fontes
  citadas no idioma original; não tenta traduzi-las sem modelo. Alvos ambíguos pedem esclarecimento.
- Esquecer usa a remoção lógica existente do PersonalModel e exclui esse facto dos novos payloads;
  não apaga o histórico bruto nem modifica o perfil-núcleo. Não há gravação passiva de factos pessoais.
  Os comandos de tarefas mantêm a sua gravação autorizada e normalização.
- Guard partilhado bloqueia confirmações/promessas de gravação sem escrita real; ofertas condicionais
  continuam permitidas. A deteção de declarações é conservadora, por regras, não um extrator geral.
- Avaliação: quatro casos PT/EN, 14 turnos, zero chamadas a modelos e zero falhas automáticas;
  as citações do inventário têm revisão humana de idioma/formato, não um passe automático.
- Validação: 2741 passed, 1 xfailed; bateria Qt 1–3/11–14 passou com Ollama local, sem Anthropic.
  Os 54 ficheiros de `data/` foram repostos após a bateria, com SHA256 iguais aos do backup.
