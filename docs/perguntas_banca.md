# Perguntas que a monografia induz

Preparação para a defesa. Cada pergunta tem a frase do texto que a induz, uma resposta curta com
número e a fonte. **Segura**: resposta pronta e curta. **Arriscada**: fechar no texto ou treinar.

## Fundamentação (Capítulo 2)

**Por que o AnomalyDINO, se há métodos melhores (UniVAD, SubspaceAD)?** (2.2) — segura
- Superam por pouco (97,8 contra 96,6 de AUROC com uma referência) e, no caso do UniVAD, combinam
  vários modelos grandes, a cerca de 0,7 s por imagem. As regras de limiar valem para qualquer
  detector com pontuação; o estudo é sobre o limiar e a operação.

**O SPARC não fez isso?** (2.4) — segura
- Não: ele corrige as features do AnomalyDINO sob mudança, com poucas imagens do lote novo, e reporta
  só AUROC e AU-PRO. Não escolhe limiar nem mede falso alarme. É complementar: poderia corrigir as
  features depois de uma troca de luz, e a calibração deste trabalho escolheria o limiar.
- Fonte: pesquisa_bibliografica.md (lido em 05/12/2026).

**E o trabalho de Thai e Anh, que também calibra com poucas imagens?** (2.3) — segura
- Usa corrupções sintéticas e certificação entre categorias; é um preprint. Este trabalho usa mudança
  real de luz (MVTec AD 2), 500 sorteios, FAR e defeitos não detectados no ponto de operação, e leva
  a calibração a um sistema.

**Se um dos trabalhos cita 299 imagens, por que você usa dez?** (2.3) — segura
- "Com dez fotos, o limite teórico é de 9,1% de falso alarme em média entre cadastros, desde que as
  peças boas futuras se comportem como as do cadastro. As 299 fotos respondem a uma exigência mais
  forte: sustentar até 1% de falso alarme com 95% de confiança, para o cadastro em uso." (Revisão do
  Astra, 05/12.)

**Por que não testou a teoria de valores extremos (EVT)?** (2.3) — arriscada, resposta curta
- "A EVT ajusta uma distribuição à cauda dos scores para extrapolar taxas muito baixas. Com até 20
  scores, há pouquíssimos pontos na cauda para ajustar. A conformal dá a garantia sem ajustar
  distribuição nenhuma, por isso foi a escolhida." Não foi testada: não afirmar que funcionaria pior.

## Metodologia (Seções 3.1 a 3.4)

**Por que o leave-one-out não quebra a garantia de falso alarme?** (3.4, Equação da garantia) — segura
- Tirar a própria foto do banco só pode aumentar as distâncias. O limiar calculado assim fica igual ou
  acima do que a teoria pede: a garantia vale, com um limiar um pouco mais alto.
- Fonte: D010.

**Você colocaria o produto em operação com dez fotos?** — segura
- Depende de quanta revisão a linha comporta. No `screw` com N = 10, o falso alarme médio é 7,6%, mas
  1 em cada 10 cadastros passa de 20,3%. Com a faixa de revisão, 6,7% das peças boas vão para um
  humano e 0,9% são rejeitadas direto; 24,2% dos defeitos recebem OK automático.
- Fonte: resultados.md, seções 2 e 6.

**Se a iluminação mudou, por que não cadastrar mais fotos?** — segura
- O experimento acrescentou fotos da luz original, e a FAR sob `shift_1` e `shift_4` ficou entre 22% e
  31% em todos os N. Cadastrar fotos da luz nova é outra intervenção: o recadastro, depois de
  confirmar que a luz mudou.
- Fonte: resultados.md, seção 5.

**O monitor disparou. Você recalibraria na hora?** — segura
- Não. Um lote com muitos defeitos também dispara o alarme do score. Primeiro se investiga a causa;
  só depois se aceita uma referência nova como normal.
- Fonte: resultados.md, seção 8.

**Por que o `vial` e não outro cenário do MVTec AD 2?** (3.1) — segura
- Todos têm as sete luzes, então qualquer um serviria para a pergunta; o `vial` é o menor (0,77 GB)
  e é um objeto sobre fundo, em que a máscara funciona. Os outros ficam como extensão.
- Fonte: D005, D015.

**Cinco frascos bastam?** (3.1) — segura
- "Com os mesmos cinco frascos, consegui medir quanto a troca de luz alterou os alarmes: com N = 20,
  a FAR deles foi de 30,8% sob `shift_1`, contra 1,4% na luz do cadastro. Os 500 sorteios variaram as
  fotos do cadastro, não os frascos. Para saber se o efeito se repete em outras peças, eu precisaria
  testar mais frascos." Por isso não há teste de hipótese.
- Não abrir com "sim": soa mais categórico do que o experimento permite (revisão do Astra, 05/12).
- Fonte: resultados.md, seção 5.

**Por que as texturas ficaram de fora?** (3.1) — segura
- Escopo: o trabalho se concentra em objetos, onde as duas opções do método (máscara de fundo e
  rotação) fazem diferença, e o experimento de iluminação também é com um objeto. A máscara por PCA
  falha em texturas. Texturas ficam como extensão.
- Fonte: D005; CLAUDE.md (método base).

## Metodologia do sistema (Seções 3.5 a 3.7)

**O que é a variância do laplaciano?** (3.5) — segura
- Uma medida de nitidez: o laplaciano realça as bordas, e uma foto desfocada tem bordas fracas, logo
  variância baixa. O corte é relativo ao lote (metade da mediana), porque o valor absoluto muda de
  produto para produto.
- Fonte: D018.

**Por que o serviço consulta o registro a cada requisição?** (3.6) — segura
- Para um cadastro novo valer na hora, sem reiniciar o serviço. Custa cerca de 1 ms por requisição.
- Fonte: D020, D021.

**Por que KS e MMD?** (3.7) — segura
- O KS compara duas distribuições de um número só (score, mediana). O embedding tem 384 dimensões, e
  a MMD compara distribuições de vetores; o teste de permutação dá o p-valor sem supor distribuição.
- Fonte: D022; pesquisa bibliográfica (Failing Loudly).

**Por que janela de 20 e critério de 0,01?** (3.7) — segura
- Fixados antes da validação, não ajustados nela. Uma janela maior dá mais poder e demora mais a
  alarmar; 0,01 é baixo porque são três sinais por janela.
- Fonte: D022.

**Por que a referência do monitor é o cadastro, e não o começo da produção?** (3.7) — segura
- O começo da produção pode ter defeitos e, se a luz já estiver errada, a referência nasce errada. O
  cadastro é normal por construção e já está no banco.
- Fonte: D022.

## Resultados e discussão (Capítulo 4)

**Por que `screw` e `pill` ficaram abaixo do artigo?** (4.1) — arriscada, treinar
- As duas são as categorias com máscara de fundo. A diferença é de 0,5 a 0,9 ponto no `screw`, quase
  sempre dentro de um desvio-padrão do artigo. A causa não foi investigada; as candidatas são a
  semente fixa da máscara (a única mudança em relação ao código oficial), a GPU (MPS contra CUDA) e
  a inferência em lote.
- Fonte: D006.

**A garantia falhou na validação do `vial`?** (4.2) — segura
- São 41 imagens: cada imagem vale 2,4 pontos de FAR. As diferenças (0,5 e 1,6 ponto) são menores
  que uma imagem. Não foi testado se a validação difere do treino.
- Fonte: resultados.md, seção 2.

**Por que o `vial` perde 48% dos defeitos?** (4.5) — segura
- O detector é mais fraco nesse cenário (AUROC de 84 a 93); o MVTec AD 2 foi feito para ser mais
  difícil. O detector é fixo neste trabalho: a contribuição está no limiar e no sistema.
- Fonte: resultados.md, seção 5.

**Por que a ponta deformada (`manipulated_front`) escapa?** (4.3) — segura se a resposta for curta
- A causa não foi isolada, mas duas explicações foram testadas e descartadas: a rotação (sem ela, o
  defeito fica ainda mais difícil) e a máscara (95,5% do defeito fica no primeiro plano). O score
  desse defeito fica só 26% acima das normais, contra 96% num risco no pescoço do parafuso.
- Fonte: D013, D014.

**Por que o limiar alto é o máximo mais a amplitude?** (4.4) — segura
- É uma heurística, fixada antes de medir. Só com normais, nada diz quão acima delas fica um
  defeito. A alternativa, um múltiplo fixo do limiar baixo, não se adapta à dispersão do produto.
- Fonte: D018.

**E o acerto do inspetor humano?** (4.4) — segura
- Não foi medido. O trabalho mede quais peças vão para revisão; a taxa final de defeitos liberados
  soma os de OK automático e os que o inspetor aprovar por engano.
- Fonte: D018.

**Oito imagens por segundo bastam para uma fábrica?** (4.6) — segura
- Depende da linha. É o limite de um processo com uma GPU nesta máquina. O caminho para escalar
  (fila, um processo por GPU, lotes) está descrito, mas o ganho não foi medido.
- Fonte: D020, D021.

**Por que não FAISS?** (4.6) — segura
- A busca exata do FAISS faz a mesma conta e só mudaria a velocidade. A aproximada mudaria os scores,
  e os limiares calibrados no cadastro deixariam de valer.
- Fonte: D003, D020.

## Introdução e Conclusão (Capítulos 1 e 5)

**Se o detector já vai tão bem com uma foto, para que pedir dez?** (1.1) — segura
- A AUROC de 96,6% com uma foto mede a ordenação das imagens, não o ponto de corte. Com uma foto não
  há como calibrar (sem leave-one-out). Com dez, a garantia é de 9,1% de falso alarme. E o detector
  também melhora com mais fotos: no `screw`, com FAR de 5%, os defeitos não detectados caem de 32,4%
  (uma foto) para 16,1% (vinte). A AUROC de 96,6% é a média das 15 categorias; no `screw`, com uma
  foto, é 90,2.
- Fonte: resultados.md, seções 1 e 3.

**O que as duas luzes nocivas mudaram no frasco?** (1.4, 4.5) — arriscada, resposta curta
- "As quatro luzes `shift` quase não mudam o brilho médio; mudam reflexos e sombras no próprio
  frasco, e por isso a máscara não ajuda. O score das peças boas sobe cerca de 30% sob essas duas
  luzes, e o dos defeitos, só 4% a 7%." Não foi analisado o que separa `shift_1` e `shift_4` das
  outras duas: não prometer essa explicação.
- Fonte: D015, D016.

**Qual é a sua contribuição, se o detector não é seu?** (1.4) — segura
- A ponte entre o benchmark e a fábrica: o limiar com garantia sem nenhum defeito (e o argumento do
  LOO), a medida da dispersão entre cadastros, a evidência de que a luz quebra a calibração, e o
  sistema de cadastro, serviço e monitor.

**"Em produção", mas sem linha real?** (1.2) — segura
- O texto delimita isso logo na introdução: o sistema foi implementado e medido numa máquina, com as
  imagens dos benchmarks. O próximo passo seria uma linha real.

**Por que recomendar pelo menos dez fotos?** (5.1) — segura
- Com dez, a garantia (9,1%) fica abaixo da meta de 10%; com a faixa de revisão, mesmo um cadastro ruim
  (percentil 95) rejeita direto só 3,4% das peças boas do `screw`, contra 9,3% com cinco fotos.
- Fonte: resultados.md, seção 6.

**Por que não usou a garantia condicional, se ela resolve a dispersão?** (5.3) — arriscada se aprofundar
- Com tão poucas fotos, ela exige um limiar bem mais alto. Com 20 fotos e a regra do máximo, a chance
  de um cadastro passar de 5% de falso alarme é de cerca de 36% (a FAR de um cadastro segue uma
  Beta(1, N): 0,95^20 ≈ 0,36). Limitar isso por cadastro subiria o limiar e deixaria passar mais
  defeitos; essa troca precisa ser medida, e por isso ficou como trabalho futuro.
- Fonte: pesquisa_bibliografica.md (teoria conformal; cálculo próprio).
