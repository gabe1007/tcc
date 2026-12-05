# Resultados consolidados (Estágios 2 a 5)

Números principais do TCC, cada um com a sua fonte, para o capítulo de Resultados. Os detalhes estão
nos notebooks e no `docs/decisoes.md`. Este documento não traz número novo: tudo foi conferido contra as
saídas dos notebooks ou recalculado das execuções salvas em 20/11/2026.

## Como ler

- **Protocolo** (CLAUDE.md, D010, D011):
  - Para cada N, 500 sorteios aninhados de N normais de treino.
  - Limiar só com os scores leave-one-out (LOO) das N imagens.
  - FAR medida nas normais não sorteadas (treino não sorteado e normais do teste, mais a validação no
    `vial`).
  - Defeitos não detectados medidos nas defeituosas do teste.
  - Imagens com defeito nunca entram no banco, no limiar ou na escolha de hiperparâmetros.
- **Detector:** AnomalyDINO com DINOv2 ViT-S/14 congelado, 672 px.
  - `bottle`: rotação das referências, sem máscara.
  - `screw`: rotação e máscara de fundo.
  - `vial`: máscara, sem rotação (D015).
- **Execuções** (em `outputs/`, fora do Git):

  | Execução | Conteúdo |
  |---|---|
  | `fewshot/20261115-164716` | `bottle` e `screw` (D011) |
  | `fewshot/20261115-171240` | `screw` sem rotação (D013) |
  | `fewshot/20261115-183214` | `vial` com máscara (D016) |
  | `fewshot/20261115-183306` | `vial` sem máscara (D016) |
  | `reproduction/20261025-160652` | reprodução (D006) |
  | `loadtest/20261120-192836` | teste de carga do serviço, commit `96b71db` (D021) |
  | `drift/20261120-205411` | validação do monitoramento, commit `ef860d8` (D022, notebook 10) |

- **Garantia 1/(N+1):** FAR esperada máxima da regra do máximo, em média entre cadastros, se as peças
  boas futuras forem permutáveis com as do cadastro (D010, D017, D018). Valores: 33,3% com N = 2, 16,7%
  com N = 5, 9,1% com N = 10 e 4,8% com N = 20.
- **Unidades:**
  - FAR e defeitos não detectados em %, médias sobre os 500 sorteios.
  - "± dp" é o desvio-padrão entre sorteios.
  - "p90" é o percentil 90 entre sorteios, que mostra um cadastro ruim.

## 1. Reprodução do método base (Estágio 2, D006)

| | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
|---|---|---|---|---|---|
| AUROC de imagem, média das 15 categorias do MVTec AD, este trabalho | 96,6 | 96,8 | 97,6 | 98,1 | 98,3 |
| AUROC de imagem, paper (Damm et al., 2025) | 96,6 | 96,9 | 97,7 | 98,2 | 98,4 |

A diferença fica em até 0,1 ponto. `screw` e `pill` ficam um pouco abaixo do paper (D006).

## 2. A garantia de falso alarme vale em média, não por cadastro (notebook 04)

Regra do máximo, por N:

| N | Garantia | `bottle` FAR | `bottle` p90 | `screw` FAR | `screw` p90 | `vial` FAR | `vial` p90 |
|---|---|---|---|---|---|---|---|
| 2 | 33,3 | 18,0 ± 17,1 | 39,7 | 15,0 ± 20,8 | 41,5 | 21,4 ± 23,6 | 59,1 |
| 5 | 16,7 | 13,2 ± 13,4 | 31,3 | 11,4 ± 12,0 | 27,3 | 13,1 ± 15,1 | 36,5 |
| 10 | 9,1 | 7,2 ± 9,0 | 20,5 | 7,6 ± 8,6 | 20,3 | 7,3 ± 9,1 | 20,2 |
| 20 | 4,8 | 3,6 ± 4,8 | 10,5 | 4,4 ± 4,8 | 10,9 | 4,2 ± 4,5 | 10,1 |

- **Média:** a FAR média ficou abaixo de 1/(N+1) em todos os N, nas três categorias. A margem é
  conservadora, como o LOO prevê (D010).
- **Ressalva do `vial`:** só nas 41 normais da validação do `vial`, a FAR passa um pouco do limite:
  9,6% contra 9,1% com N = 10 e 6,4% contra 4,8% com N = 20 (notebook 08).
- **Dispersão:** é do tamanho da média. Com N = 5, 1 em cada 10 cadastros passa de 27% a 37% de FAR. Só
  com N = 20 o p90 cai para cerca de 10%.
- **Média + 3σ:** dá menos alarmes (2% a 11%) sem garantia, e em `screw` deixa passar de 33% a 52% dos
  defeitos. Aqui ela é aplicada ao score da imagem; no MVTec AD 2 o baseline usa valores por pixel, então
  não se compara diretamente.
- **Conformal (α = 0,1):** só existe a partir de N = 9.

## 3. Mais imagens melhoram o detector, mas a regra converte a melhora em menos alarmes (notebooks 04, 05)

Regra do máximo, em %:

| N | `bottle` não detectados | `screw` não detectados | `vial` não detectados | AUROC `bottle` | AUROC `screw` | AUROC `vial` |
|---|---|---|---|---|---|---|
| 2 | 0,9 | 28,7 | 50,1 | 99,9 | 91,8 | 83,9 |
| 5 | 0,6 | 22,4 | 47,4 | 99,9 | 93,3 | 90,2 |
| 10 | 0,9 | 24,2 | 47,8 | 100,0 | 94,2 | 92,1 |
| 20 | 0,5 | 26,8 | 47,8 | 100,0 | 95,0 | 92,9 |

- **O detector melhora com N.** Com N = 1, o AUROC é 99,8 em `bottle` e 90,2 em `screw`. Com o limiar
  ideal a uma FAR fixa de 5%, os defeitos não detectados em `screw` caem de 32,4% (N = 1) para 16,1%
  (N = 20). Com FAR de 1%, caem de 58,1% para 36,7%.
  - Esses números não estão na tabela acima, que é da regra do máximo. Saem da tabela de não
    detectados por N e FAR do notebook 05 (`results.mean_miss_curve`). O AUROC com N = 1 sai do
    `auroc.csv` da mesma execução; a tabela começa em N = 2 porque N = 1 não tem LOO.
  - **Limiar ideal:** em cada cadastro, o limiar mais baixo cuja FAR nas normais não sorteadas fica
    em até 5% (ou 1%), e depois a média sobre os sorteios. Ele usa as normais de avaliação, que a
    fábrica não tem, então serve só para medir o detector, nunca para operar.
- **Os não detectados quase não mudam com N na regra do máximo.** A regra gasta cada imagem a mais
  baixando a FAR, não pegando mais defeitos. Comparar N exige uma FAR fixa.
- **Limite do detector em `screw`:** mesmo com o limiar ideal e N = 20, cerca de 16% dos defeitos passam
  com FAR de 5%. As falhas se concentram em `manipulated_front` (52% não detectados) e `thread_side`
  (18%).
- **Distância entre a regra e o limiar ideal** (`screw`): de 8,5 a 14,7 pontos.
  - O limiar dentro de cada cadastro responde por 1,7 a 4,2 pontos.
  - O resto vem da dispersão da FAR entre cadastros: 9,9 a 16,1 pontos, menos 3,2 a 4,8 de uma parcela
    de sorteio negativa, de causa não investigada (D017).
  - Conhecer os defeitos não eliminaria essa parte. Mais imagens normais a reduzem.

## 4. A rotação das referências é indispensável em peças que giram (notebook 06, D013)

`screw` sem rotação:

| | Com rotação | Sem rotação |
|---|---|---|
| AUROC, N = 20 | 95,0 | 90,0 |
| AUROC, N = 1 | 90,2 | 63,5 |
| Não detectados com FAR 5%, N = 20 | 16% | 33% |
| Não detectados com FAR 5%, N = 1 | 32% | 84% |

- **Equivalência:** uma imagem com rotação (AUROC 90,2) vale cerca de vinte sem rotação (90,0).
- **Hipótese refutada:** a de que a rotação esconde a ponta deformada (`manipulated_front`). Sem rotação,
  o AUROC desse tipo cai de 87,0 para 80,5 com N = 20.
- **A máscara também não é a causa:** pelo menos 95,5% da área de cada defeito fica no primeiro plano.
- **Em aberto:** a dificuldade do `manipulated_front`.

## 5. Mudança de iluminação quebra o limiar, e mais imagens não ajudam (notebook 08, D015, D016)

`vial` do MVTec AD 2, com só 5 frascos normais e 15 defeituosos por luz: os números são tamanhos de
efeito, sem teste estatístico.

- **Duas luzes quebram o limiar.** Sob `shift_1` e `shift_4`, a FAR do máximo fica entre 22% e 31% em
  todos os N, de 2 a 20.
  - Com N = 20: 30,8% e 24,4%, contra 1,4% na luz do treino e um limite de 4,8%.
  - A FAR passa do limite a partir de N = 4.
  - Com N = 2 sobe (27,3% e 26,1%), mas fica abaixo de 33,3%.
  - Mais imagens não ajudam, porque todas são da luz do treino.
- **As outras quatro luzes ficam dentro do limite com a máscara:** com N = 20, de 1,8% a 4,4%.
- **A luz desloca o score das normais muito mais que o dos defeitos.** Pareado, com N = 10: +29,7%
  contra +6,6% sob `shift_1`, e +27,4% contra +4,1% sob `shift_4`.
- **A máscara protege contra mudanças de exposição.** Sob `underexposed`, com N = 20:
  - FAR de 4,4% com máscara e 60,0% sem;
  - AUROC dentro da própria luz de 88,8 com máscara e 81,8 sem.

  A queda dos não detectados sem máscara (de 46,9% para 18,3%) é deslocamento do ponto de operação, não
  detecção melhor (D017).
- **Fluxo sem rótulos:** a taxa de alarmes muda só de 2 a 6 pontos entre a luz do treino
  (`test_private`) e as luzes misturadas (`test_private_mixed`). É um sinal fraco para o monitoramento.
  - **Composição dos conjuntos:** cada um tem 276 imagens, 78 normais e 198 defeituosas, e por isso
    alarma muito em qualquer luz. A contagem foi conferida na fonte pelo Astra (revisão de 20/11, D019):
    Tabela 4 do preprint e Tabela 3 da versão publicada do paper do MVTec AD 2.

## 6. Cadastro de produto e faixa de revisão humana (Estágio 4, notebook 09, D018)

**O cadastro.**
- Valida as imagens: ilegível, tamanho, resolução, desfoque e quase duplicata, ficando a mais nítida.
- Calibra com a mesma conta dos experimentos. Com as 5 imagens do sorteio 0, os scores LOO são idênticos
  aos das tabelas em `bottle`, `screw` e `vial`.
- Nenhuma das 820 normais de treino é recusada, nem as 41 da validação do `vial`.

**Dois limiares.**
- **Baixo:** o máximo LOO.
- **Alto:** o baixo mais a amplitude dos scores LOO. É uma heurística fixada antes da medição.
- **Faixas:** abaixo do baixo, OK automático; entre os dois, revisão humana; acima do alto, rejeição
  direta.

Com N = 10, em %:

| | OK automático | Revisão | Rejeição direta |
|---|---|---|---|
| `screw`, normais | 92,4 | 6,7 | 0,9 |
| `screw`, defeituosas | 24,2 | 39,2 | 36,7 |
| `bottle`, normais | 92,8 | 4,8 | 2,5 |
| `bottle`, defeituosas | 0,9 | 10,6 | 88,4 |

- **Alarmes automáticos:** a faixa de revisão tira deles a maior parte da FAR do limiar baixo a partir
  de N ≈ 5. Em `screw` com N = 10, a FAR de 7,6% vira 0,9% de rejeição direta e 6,7% de revisão.
- **Defeitos com OK automático:** não mudam. A taxa final de defeitos liberados pela linha depende
  também das decisões humanas, que o experimento não mede.
- **Cadastro ruim** (p95 entre sorteios): a rejeição direta de peças boas em `screw` é de 50,0% com
  N = 2, 9,3% com N = 5, 3,4% com N = 10 e 1,2% com N = 20.
- **Sob `shift_1` e `shift_4`** (`vial`, N = 10): as peças boas vão para revisão (25,7% e 22,6%), quase
  nunca para rejeição direta (0,8%). Na linha, a mudança de luz apareceria como um salto na taxa de
  revisão.

**Produtos registrados** (MLflow, alias `production`, commit `ece6ca9`, sem alterações locais; N = 10,
seed 0, nenhuma imagem recusada):

| Produto | Versão | Rotação | Máscara | Limiar baixo | Limiar alto | Corte de nitidez |
|---|---|---|---|---|---|---|
| `bottle` | v2 | sim | não | 0,1204 | 0,1628 | 16,29 |
| `screw` | v3 | sim | sim | 0,1469 | 0,1947 | 11,29 |
| `vial` | v2 | não | sim | 0,2445 | 0,3289 | 38,24 |

**Histórico das versões:**
- As versões anteriores (`bottle` v1, `screw` v1 e v2, `vial` v1) foram feitas antes de o relatório
  gravar o corte de nitidez (D019).
- A v1 de `screw` foi feita com código ainda não commitado.
- Todas as versões têm os mesmos limiares: o cadastro é reproduzível.

## 7. Serviço de inferência e teste de carga (Estágio 5, D020, D021)

**O serviço decide como os experimentos.** Ele carrega a versão `production` de cada produto e dá às
imagens de teste o mesmo score do sorteio correspondente nas tabelas dos experimentos (diferença
relativa abaixo de 1e-5 em `bottle`, `screw` e `vial`). O corte de nitidez do cadastro não barrou
nenhuma das 383 imagens de teste, inclusive nas 7 luzes do `vial`, e também não detecta mudança de luz.

**Desempenho** (`loadtest/20261120-192836`; Apple M4 Pro, MPS; um processo, uma imagem por vez):

| Produto | p50 | p99 | Throughput | Com mapa de calor (p50) |
|---|---|---|---|---|
| `bottle` | 132 ms | 140 ms | 7,5/s | 147 ms |
| `screw` | 133 ms | 134 ms | 7,5/s | 153 ms |
| `vial` | 119 ms | 121 ms | 8,4/s | 171 ms |

- **Etapas:**
  - Nos produtos com rotação, a busca no banco é a etapa mais cara (66 ms), seguida do DINOv2 (54 ms).
  - No `vial`, sem rotação, o DINOv2 domina (83 ms contra 16 ms da busca).
  - Consultar o registro custa cerca de 1 ms por requisição, e carregar um banco de 270 MB, cerca de
    70 ms.
- **Clientes simultâneos:** o throughput vai de 7,5/s com um cliente a cerca de 8,0/s com 2 a 8, e a latência cresce
  com a fila (p50 de 1,0 s com 8). Esse é o limite de um processo com uma GPU.
- **Memória na GPU:** modelo de 84 MB, mais 272 MB por banco com rotação e 46 MB no `vial`. O pool do
  MPS fica em 1,1 GB nas leituras entre cenários, depois que a busca passou a usar blocos de 16.384
  linhas; com os blocos dos experimentos ia a 2,8 GB. O pico durante a inferência não foi medido.
- **Saturação, não capacidade de escala:** o teste mostra o limite de um processo; o ganho de uma
  fila com mais workers não foi medido.

## 8. Monitoramento sem rótulos sob mudança de luz (Estágio 5, notebook 10, D022)

**O monitor:** o serviço registra cada inspeção, e janelas de inspeções consecutivas são comparadas
com as N imagens do cadastro da versão, sem rótulos, em três sinais:
- o score, por KS unilateral contra os scores LOO;
- a mediana das distâncias dos patches do produto ao banco, também por KS unilateral;
- o embedding da imagem, por MMD com permutação (exato nas janelas de 5).

Os parâmetros (janela W = 20, α = 0,01 por sinal) foram fixados antes da rodada
(`drift/20261120-205411`, commit `ef860d8`, sem alterações locais; figura
`outputs/figures/10_monitoring_lights.png`).

**Numa linha de peças boas** (os 5 frascos normais de cada luz, uma janela):
- score e embedding alarmaram sob `shift_1` e `shift_4`, as duas luzes que quebram o limiar
  (seção 5): p = 0,0003 e 0,0020 no score, 0,0097 e 0,0067 no embedding (teste exato sobre as 3.003
  divisões). Nenhum sinal alarmou nas outras quatro luzes nem na luz do cadastro;
- a mediana das distâncias sobe de 20% a 32% sob quatro luzes, mas fica em p = 0,030 com 5 imagens.

É uma janela por luz, uma observação.

**Falso alarme do monitor** (normais da luz do cadastro):
- score e mediana: 0 de 40 janelas de 20 (três produtos) e 0 de 64 janelas de 5 (`vial`, as mesmas
  imagens). O α é o critério de alarme, não um nível garantido: os valores LOO da referência e as
  inspeções dependem do mesmo cadastro;
- embedding: 1 de 16 janelas de 20 e 1 de 64 de 5 no cadastro do `vial`; nenhuma no `bottle` e no
  `screw`. Algumas janelas de 20 ficam tão perto de α que o alarme depende da semente das permutações
  (2 e 3 de 16 em versões anteriores, D022). Sorteando 40 referências de 10 entre as normais (1.000 permutações, notebook 10), a média
  fica perto de α (0,8% a 1,5%), e de 87,5% a 95% dos sorteios não alarmam nenhuma vez; o pior chega
  a 13% a 40%. O cadastro do `vial` (6,2%) fica acima da média. O nível do teste de permutação vale em
  média entre cadastros, como a garantia do limiar (seção 2).

**Com muitos defeitos, nenhum sinal separa defeito de luz.** Os conjuntos de teste têm de 72% a 76% de
defeitos.
- O score alarma nesses conjuntos em qualquer luz.
- Mediana e embedding resistem aos defeitos pequenos do `screw` (0 de 8 janelas), não aos grandes do
  `bottle` (4 de 4).
- Do `test_private` para o `test_private_mixed`, a parcela de janelas com alarme sobe nos três sinais:
  score de 46% para 92%, mediana de 23% para 69% e embedding de 8% para 23%.

**Leitura para a produção:**
- O alarme do score (ou a taxa de revisão) contra o cadastro abre uma investigação; o recadastro com a
  luz nova depende de confirmar que a luz mudou.
- Que mediana e embedding sirvam de aviso precoce é hipótese: eles mudam também com luzes que não
  quebram o limiar, mas a antecedência do alerta não foi medida.
- Separar um lote ruim de uma luz nova pede a revisão humana.

## 9. O que isso responde da pergunta de pesquisa

**Pergunta:** com N imagens normais, como calibrar o limiar sem defeitos, e com que FAR e defeitos não
detectados, em condições normais e sob mudança de iluminação?

1. **Calibração.** A regra do máximo sobre scores LOO dá a FAR prometida, 1/(N+1), em média nas três
   categorias, sem nenhum defeito. Entre os limiares escolhidos dentre os N scores de calibração, e com
   as peças boas futuras permutáveis com as do cadastro, nenhum garante FAR menor (D010, D017). N = 1
   não calibra.
2. **Desempenho em condições normais.** Depende do produto, mais do que da regra. `bottle` perde menos
   de 1% dos defeitos com qualquer N. Com a regra do máximo, `screw` perde de 22% a 29% e `vial` cerca
   de 48%. Esses defeitos recebem OK automático e não chegam à revisão. A faixa de revisão atua só nos
   defeitos acima do limiar baixo: decide quais vão para um humano e quais são rejeitados direto. Em
   `screw` com N = 10, são 24,2% de OK automático, 39,2% em revisão e 36,7% de rejeição direta.
3. **O problema prático da calibração com poucas imagens é a instabilidade entre cadastros, não a média.**
   Com N = 5, 1 em cada 10 cadastros passa de 27% de FAR. Daí as recomendações do cadastro:
   - N ≥ 10;
   - mostrar a garantia com a sua condição;
   - faixa de revisão;
   - monitorar a taxa de alarmes e de revisão por produto.
4. **Sob mudança de iluminação, a calibração do cadastro não vale.** Duas de seis luzes levam a FAR a
   22–31%, e mais imagens do cadastro não corrigem. A máscara de fundo protege só contra exposição. A
   mudança precisa ser detectada pelo monitoramento e corrigida com recadastro. Sem rótulos, comparar
   os scores da linha com os do cadastro achou as duas luzes nocivas com 5 peças boas, sem falso
   alarme nas normais (seção 8). A investigação e o recadastro depois do alarme não foram testados.

## 10. Em aberto e limitações

- **Em aberto:**
  - a causa da dificuldade do `manipulated_front` (mapas de calor sugeridos);
  - a causa da parcela de sorteio negativa (D017).
- **Limitações:**
  - Só 5 frascos normais por luz no `vial`.
  - Três categorias, sem texturas (decisão do Gabriel).
  - Uma só iluminação de treino.
  - Limiar alto heurístico.
  - Decisões humanas da revisão não medidas.
  - Rotação e máscara declaradas pelo operador.
  - Desempenho do serviço medido numa só máquina (Apple M4 Pro), num processo só.
  - Monitor validado numa só categoria com mudança de luz, com uma janela de 5 normais por luz e
    conjuntos de teste muito mais defeituosos que uma linha.
