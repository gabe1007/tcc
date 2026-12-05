# Registro de decisões técnicas

Problemas encontrados e decisões de engenharia ao longo do TCC, com as alternativas descartadas.
Serve de fonte para a Metodologia, a Arquitetura e a Discussão (atritos entre benchmark e produção)
da monografia. Uma entrada por decisão, em ordem cronológica. Uma decisão revista ganha uma entrada
nova que aponta para a antiga, sem apagar a original.

Formato: **Problema/contexto**, **Opções**, **Decisão**, **Consequência**, **Monografia** (onde entra).

---

## D001 — Ambiente com uv, Python 3.12 e versões exatas (17/10/2026)

**Contexto:** o Mac (Apple M4 Pro, 48 GB) só tem o Python 3.9.6 do sistema. O protocolo exige
reprodutibilidade.

**Opções:** (a) venv + `requirements.txt` sobre o Python do sistema; (b) conda; (c) uv.

**Decisão:** (c). O uv baixa e fixa o próprio Python (`.python-version` = 3.12), grava as dependências
diretas com versão exata no `pyproject.toml` (`==`) e todas as transitivas no `uv.lock`. O Python 3.9
já está fora de suporte nas versões recentes de PyTorch e NumPy. O conda duplicaria o gerenciamento de
ambiente sem ganho.

**Consequência:** `uv sync` recria o ambiente idêntico. Versões principais: torch 2.14.1,
torchvision 0.29.1, numpy 2.5.4, scikit-learn 1.9.1.

**Monografia:** Metodologia (ambiente e reprodutibilidade).

## D002 — Dados fora do Git (17/10/2026)

**Contexto:** MVTec AD e MVTec AD 2 são CC BY-NC-SA 4.0. Bancos de memória e embeddings são
derivados das imagens.

**Decisão:** dataset em `data/` e artefatos em `outputs/`/`mlruns/`, todos no `.gitignore`. O README
indica os downloads oficiais. Nada de espelhos (Kaggle/Hugging Face).

**Consequência:** o repositório pode ser público sem redistribuir dados. A reprodução exige baixar o
dataset na página da MVTec.

**Monografia:** Metodologia (dados e licença).

## D003 — kNN exato em PyTorch em vez de FAISS nos experimentos (17/10/2026)

**Problema:** torch 2.14.1 e faiss-cpu 1.15.1 (wheels do PyPI) trazem cada um a sua `libomp.dylib`.
No macOS, carregar os dois no mesmo processo aborta com `OMP: Error #15: Initializing libomp.dylib,
but found libomp.dylib already initialized`. Inverter a ordem dos imports não resolve.

**Opções:**
- (a) `KMP_DUPLICATE_LIB_OK=TRUE`: contorno que a própria mensagem de erro chama de inseguro e não
  suportado; pode produzir resultados incorretos sem aviso. Inaceitável para os experimentos.
- (b) FAISS via conda (que compartilha um único OpenMP): sai do ambiente fixado pelo uv (D001).
- (c) kNN exato em PyTorch.

**Decisão:** (c). A distância de cosseno ao vizinho mais próximo é `1 − max(Q·Bᵀ)` com os vetores
normalizados. É o mesmo cálculo do `faiss.IndexFlatIP` (busca exata), então o resultado é idêntico.
Com N ≤ 20, o banco tem no máximo algumas centenas de milhares de patches de 384 dimensões, e a busca
por produto matricial roda no MPS. Verificado: banco de 20.000 × 384 contra 1.024 patches de consulta
no MPS, junto com scikit-learn (PCA, AUROC) no mesmo processo, sem conflito.

**Consequência:** desvio do método oficial do AnomalyDINO, que usa FAISS, só na implementação: o
resultado matemático é o mesmo. O FAISS volta a ser avaliado no serving (Estágio 5), dentro do
container Linux, onde as wheels usam o OpenMP do GCC. Observação: o scikit-learn também traz uma
`libomp.dylib`. Conviveu com o torch nos testes, mas fica o alerta se aparecer o mesmo erro em rotinas
paralelas do sklearn.

**Monografia:** Metodologia (implementação do método base); Discussão (atritos de produção: conflito
de dependências nativas em Apple Silicon).

## D004 — Notebooks versionados sem saídas (nbstripout) (24/10/2026)

**Problema:** um `.ipynb` guarda as figuras dentro do próprio arquivo. O notebook `02_defects` mostra
imagens do MVTec AD, e commitá-lo com as saídas versionaria imagens do dataset (CC BY-NC-SA 4.0), o que a
D002 proíbe.

**Opções:** (a) limpar as saídas à mão antes de cada commit: depende de lembrar, e um esquecimento vaza
imagens para o histórico; (b) `nbstripout` só nos notebooks com imagens: exige lembrar de incluir cada
notebook novo; (c) `nbstripout` em todos os notebooks.

**Decisão:** (c). Um filtro do Git (`.gitattributes`) apaga as saídas no momento do commit; a cópia local
continua com elas. As figuras que vão para a apresentação e a monografia são salvas em `outputs/eda/`.

**Consequência:** no Git, os notebooks aparecem sem tabelas e gráficos; para vê-los, é preciso executar.
O filtro precisa ser ativado uma vez por clone (`uv run nbstripout --install`, no README). Sem isso, o
Git não aplica o filtro e as saídas voltariam a ser commitadas.

**Monografia:** Metodologia (dados e licença; reprodutibilidade).

## D005 — Categorias do estudo: `bottle` e `screw` + um cenário do MVTec AD 2, sem textura (25/10/2026)

**Contexto:** a análise exploratória (notebooks 01 a 03) levantou critérios para escolher as categorias do
MVTec AD: tamanho do holdout normal (precisão do FAR), número de defeitos (precisão da taxa de defeitos
não detectados), defeitos que o detector não vê por natureza (anomalias lógicas), diluição dos defeitos
na grade de patches e variação das peças normais (rotação).

**Opções descartadas:**
- `toothbrush`: holdout de 52 normais com N = 20 (degrau de 1,9% no FAR) e só 30 defeitos.
- `cable`: o `cable_swap` é uma anomalia lógica que o AnomalyDINO não detecta (AUROC no acaso, segundo o
  paper). Os defeitos não detectados viriam do detector, não do limiar, e confundiriam o estudo.
- Uma textura (`carpet` ou `leather` eram as candidatas): o Gabriel optou por não incluir.

**Decisão:**
- `bottle`: objeto alinhado, defeitos grandes, 0% diluídos. É o controle fácil e a categoria da reprodução.
- `screw`: objeto difícil. Tem os menores defeitos do dataset (área mediana de 0,3% da imagem), gira em
  qualquer ângulo (correlação média entre normais de 0,31), holdout de 341 e 119 defeitos.
- Um cenário do MVTec AD 2 (`vial` ou `fruit_jelly`, os menores downloads) para a mudança de iluminação.

A escolha é provisória até a reprodução: se o AUROC de `screw` sair perto de 100%, ele deixa de servir
como caso difícil e a escolha é revista.

**Consequência:** os resultados não cobrem texturas. Isso entra como limitação: a generalização das regras
de limiar para texturas não é avaliada. O contraste `bottle` × `screw` permite mostrar como a variação das
peças normais afeta o N necessário.

**Monografia:** Metodologia (seleção das categorias, com as figuras e tabelas dos notebooks 01 a 03);
Limitações (sem texturas).

## D006 — Implementação e reprodução do AnomalyDINO (25/10/2026)

**Contexto:** antes de implementar, o código oficial (`dammsi/AnomalyDINO`, commit `b9d1c26`, dez/2025) foi
lido por inteiro e a configuração dos números-alvo foi conferida no paper (arXiv:2405.14529v3, Tabelas 2
e 6). Os números de destaque (96,6 / 96,9 / 97,7 / 98,2 / 98,4) são do AnomalyDINO-S a **672 px**, com o
pré-processamento "agnostic". O script oficial usa 448 px por padrão.

**O que o código oficial faz (e a nossa implementação copia):**
- Lê a imagem em RGB (tons de cinza viram 3 canais iguais), redimensiona o lado menor (bicúbico, com
  antialias), normaliza com a média e o desvio do ImageNet e recorta para múltiplo de 14. No MVTec AD não
  há recorte: as imagens são quadradas, e 448 e 672 são múltiplos de 14.
- Features: última camada do DINOv2 ViT-S/14, um vetor de 384 números por patch.
- kNN com k = 1 e distância de cosseno; score da imagem = média do top 1% de patches.
- "Agnostic": cada referência é aumentada com 8 rotações (0° a 315°, de 45° em 45°, borda espelhada),
  em **todas** as categorias.
- Máscara de fundo por PCA só em `capsule`, `hazelnut`, `pill`, `screw` e `toothbrush`, e só nas imagens
  de teste; os patches de fundo recebem distância 0.
- Referências **não sorteadas**: a seed s usa o s-ésimo bloco de N imagens de `train/good` em ordem
  alfabética. São 3 seeds.

**Decisões:**
- **Mesma configuração do paper na reprodução** (672 px, agnostic, mesma escolha de referências). O
  sorteio aleatório com dezenas de seeds fica para o Estágio 3; ali está a contribuição do TCC.
- **OpenCV (`opencv-python-headless`)** para a rotação e a limpeza da máscara, as mesmas funções do
  código oficial. Com outra biblioteca, a borda da imagem girada sairia diferente. Ao contrário do FAISS
  (D003), ele não traz uma `libomp` própria e conviveu com torch, MPS e scikit-learn.
- **DINOv2 fixado no commit `7764ea0`** (jun/2026) do `facebookresearch/dinov2`. Sem isso, o
  `torch.hub` baixa a versão mais recente do repositório, e a reprodução poderia mudar sozinha.
- **PCA da máscara com `random_state=0`.** O código oficial usa PCA randomizado sem semente, o que deixa
  a máscara não determinística. É a única mudança em relação ao código oficial.
- **Features extraídas uma vez por categoria.** As features das imagens de teste não dependem de N nem da
  seed, então são reaproveitadas em todas as combinações (só em memória, nada salvo em disco).
- **MLflow adiado para o Estágio 3.** Na reprodução, cada execução grava em
  `outputs/reproduction/<data-hora>/` a config, os scores por imagem, o AUROC e os metadados (commit do
  repositório, commit do DINOv2, versão do torch, device).

**Consequência:** a reprodução bateu com o paper. AUROC de imagem (%), média das 15 categorias, média ±
desvio entre as 3 seeds:

| N | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Paper (Tabela 2) | 96,6 ± 0,4 | 96,9 ± 0,7 | 97,7 ± 0,2 | 98,2 ± 0,2 | 98,4 ± 0,1 |
| Nossa reprodução | 96,6 ± 0,5 | 96,8 ± 0,8 | 97,6 ± 0,3 | 98,1 ± 0,2 | 98,3 ± 0,1 |

Por categoria (Tabela 6), 13 de 15 batem a ±0,2 ponto em todos os N, incluindo `bottle` (idêntico). As
exceções são duas categorias com máscara, sempre um pouco abaixo do paper: `pill` (−0,2 a −0,5) e
`screw` (−0,5 a −0,9; nossa: 92,7 / 93,0 / 91,8 / 92,6 / 93,9; paper: 93,2 / 93,5 / 92,7 / 93,5 / 94,7).
A diferença fica dentro de cerca de 1 desvio do paper, exceto no `screw` com N = 1 (−0,5 com desvio de
0,3). A causa não foi investigada. Candidatas: a semente fixa do PCA da máscara, diferenças numéricas
entre MPS e CUDA, ou a inferência em lote. Como `screw` é uma das categorias do estudo (D005), vale uma
verificação curta antes do Estágio 3.

Tempo: 40 min para as 15 categorias no M4 Pro (13 min só no `cable`, por causa do modo de baixo consumo
da bateria; nas demais, de 1 a 2,6 min cada). A extração roda a 79 ms por imagem a 672 px no MPS; o tempo
publicado (60 ms a 448 px numa A40) não vale para o Mac. Execução: `outputs/reproduction/20261025-160652/`.

Falha encontrada: os metadados dessa execução gravaram o commit `24caa3d`, mas o código da reprodução
ainda não estava commitado. O commit não contém o código que gerou os números. Corrigido: os metadados
passam a gravar também `git_dirty`, e as execuções que vão para a monografia devem rodar com o código
commitado.

**Monografia:** Metodologia (método base e reprodução); Resultados (tabela de reprodução).

## D007 — Distâncias por par de imagens em vez de um banco por sorteio (14/11/2026)

**Problema:** o Estágio 3 precisa de scores para muitas combinações de N e sorteio: as N imagens de
calibração (em LOO), as normais não sorteadas do treino e todo o teste, com 50 seeds × 8 valores de N
em `bottle` e `screw`. Montar um banco e rodar o kNN para cada combinação, como na reprodução, custaria
cerca de 18 vezes o volume da reprodução (estimativa de 12 h no Mac).

**Opções:**
- (a) Um banco e uma busca por combinação: simples, mas lento, e qualquer regra nova exigiria rodar
  tudo de novo.
- (b) Menos seeds ou menos valores de N: viola o protocolo (dezenas de sorteios).
- (c) Decompor a busca por imagem de referência.

**Decisão:** (c). A distância de um patch ao banco é a menor distância a qualquer patch do banco, e o
banco é a união das referências (cada uma com as suas 8 rotações). Logo
`d(patch, banco de S) = min sobre r ∈ S de d(patch, r)`. Calcula-se uma vez, para cada imagem de
consulta e cada imagem de treino, a distância de cada patch da consulta ao patch mais próximo daquela
referência (`pairwise_patch_distances` em `src/tcc/scoring.py`). Depois, qualquer banco é um `min`
sobre N colunas (`subset_distances`), e o LOO é deixar de fora a coluna da própria imagem, o que tira
junto todas as rotações dela. Tensores: consulta × referência × patch, em float32, cerca de 0,6 GB em
`bottle` e 1,4 GB em `screw`. As features das referências são extraídas uma a uma (gerador), então só
uma referência com as suas rotações fica na memória.

**Verificação:**
- Testes (`tests/test_scoring.py`): o `min` sobre um subconjunto é igual à busca no banco montado com
  esse subconjunto (com rotações e fatiamento), e deixar uma referência de fora remove todas as suas
  vistas.
- Dados reais: o protocolo do paper (mesmas referências, seeds 0 a 2, N = 1 a 16) passado pelo caminho
  novo e comparado imagem por imagem com a reprodução de 25/10 (`outputs/reproduction/20261025-160652`).
  `bottle`: 1.245 scores, diferença máxima de 1,2 × 10⁻⁷. `screw` (com máscara): 2.400 scores, diferença
  máxima de 6,0 × 10⁻⁸. As diferenças são do arredondamento de float32, e o AUROC é idêntico em todos
  os N e seeds.

**Consequência:** o resultado é exato, não uma aproximação. O custo passa para um cálculo único por
categoria: cerca de 14 ms por par de imagens no MPS a 672 px, o que dá cerca de 15 min em `bottle`
(292 consultas × 209 referências) e 40 min em `screw` (480 × 320), mais a extração das features. Esse
resultado fica em cache em `outputs/` (fora do Git, por ser derivado das imagens; D002). Os sorteios e
as regras de limiar rodam depois em minutos, e uma regra nova não exige uma nova busca. O truque só vale
para k = 1 e para um banco que é a união de referências inteiras. Um banco com subamostragem de patches
(*coreset*, como no PatchCore) quebraria a decomposição.

**Monografia:** Metodologia (desenho experimental e custo computacional).

## D008 — Testes verificados por injeção de bugs (14/11/2026)

**Problema:** os testes passavam, mas não se sabia se pegariam um erro. Para medir, 23 bugs foram
injetados um por vez numa cópia do código (teste de mutação feito à mão). Em `scoring.py` e `data.py`,
12 de 12 foram detectados. Em `features.py`, só 1 de 11: imagem em BGR, falta da normalização do ImageNet,
redimensionamento bilinear, rotação com sinal invertido ou borda preta e máscara sem inversão de sinal,
sem dilatação ou com outro limiar passavam sem aviso. `reproduce.py` não tinha teste.

**Opções:** (a) confiar só na reprodução ter batido com o paper: valida o código de hoje, mas não avisa
se uma mudança futura quebrar o pré-processamento, e conferir custa 40 min; (b) testes unitários de
comportamento; (c) teste de regressão da cadeia inteira.

**Decisão:** (b) e (c).
- `tests/test_features.py`: leitura em RGB e em tons de cinza, normalização, interpolação bicúbica,
  recorte nas duas dimensões, sentido e borda da rotação, ordem das imagens entre lotes (com um modelo
  falso no lugar do DINOv2) e a máscara (os dois sinais do PCA, dilatação, fechamento e limiar).
- `tests/test_reproduce.py`: `bottle` com N = 1 e seeds 0 e 1, comparando o AUROC e seis scores com a
  execução `20261025-160652`. Marcado como `slow` (carrega o DINOv2, ~15 s) e fora da execução padrão:
  `uv run pytest -m slow`.

**Consequência:** 28 bugs injetados (os 23 mais 5 novos em `features.py` e `reproduce.py`), 28 detectados.
Lacuna conhecida: o zeramento do fundo pela máscara em `reproduce.py` não é coberto, porque `bottle` não
usa máscara. A regressão compara com valores obtidos no MPS; em CPU a tolerância (0,001 no score) pode
precisar de ajuste. O código do Estágio 3 (LOO, calibração, métricas) deve passar pela mesma verificação.

**Monografia:** Metodologia (reprodutibilidade e verificação do código).

## D009 — Conteúdo e armazenamento das tabelas de distâncias (14/11/2026)

**Contexto:** implementação da tabela do D007 (`src/tcc/distances.py`, config
`configs/fewshot_calibration.yaml`) para `bottle` e `screw`.

**Decisões:**
- **Linhas (consultas):** todas as normais de `train/good`, em ordem alfabética, seguidas de todo o
  `test/`, também em ordem. **Colunas (referências):** as mesmas normais de `train/good`, na mesma ordem,
  então a linha i é a coluna i para as imagens de treino. Cada imagem de treino pode ser sorteada para o
  banco, ser calibração (LOO: a coluna dela fica de fora) ou servir para estimar a FAR quando não é
  sorteada. As imagens de teste, normais ou defeituosas, são só linhas: nunca entram num banco. O código
  confere que `train/` só tem normais.
- **Máscara de fundo calculada para todas as consultas** de `screw`, inclusive as de treino, porque em
  produção ela é calculada para toda imagem que chega. As referências não são mascaradas, como no
  código oficial (`--mask_ref_images` vale `False`; D006).
- **Um arquivo por categoria** (`outputs/distances/vits14_672_agnostic/<categoria>.pt`, fora do Git;
  D002), com a tabela, as máscaras, a grade, o nome, o split e o tipo de defeito de cada linha, e os
  metadados (configuração, commit e `git_dirty`, commit do DINOv2, versão do torch, device, tempo). O
  nome da pasta carrega a configuração do detector: uma configuração nova precisa de uma pasta nova,
  porque tabelas existentes são reaproveitadas sem recálculo.
- **Retomada:** categorias com tabela salva são puladas, e o arquivo é gravado com outro nome e
  renomeado no fim, para que uma execução interrompida não deixe um arquivo pela metade que pareça
  pronto.
- **Laço das referências separado do de `reproduce.py`:** o novo é um gerador (uma referência por vez
  na memória), o antigo guarda todas num dicionário. São seis linhas parecidas. Unificar mexeria no
  código da reprodução, coberto pela regressão do D008, sem ganho para o experimento.

**Verificação:** três testes rápidos com o modelo falso do D008 e uma categoria sintética com o índice
embaralhado (ordem das linhas e colunas, linha i = coluna i, imagens de teste fora das colunas,
máscara em todas as consultas). Oito bugs injetados um por vez (ordenação, ordem treino/teste, teste
entre as referências, máscara só no teste ou ignorada, nomes das imagens, contagem de referências):
8 de 8 detectados. A rotação não é coberta pelos testes rápidos, e sim pelo teste lento
(`tests/test_distances.py`, `-m slow`), que lê as tabelas salvas e confere os scores do protocolo do
paper contra a reprodução (`20261025-160652`), com tolerância de 10⁻⁵.

**Consequência:** execução de 15/11/2026 no MPS: `bottle` em 8,6 min (292 × 209 × 2.304, 0,56 GB) e
`screw` em 23,6 min (480 × 320 × 2.304, 1,42 GB), cerca de metade da estimativa. O teste lento passou
nas duas categorias.

**Problema encontrado:** os metadados gravavam `torch.__version__`, que é um objeto `TorchVersion` e não
uma string, e o `torch.load(weights_only=True)` (o modo seguro, que não executa código do arquivo)
recusava abrir as tabelas. Corrigido no código (`str(...)`). Os dois arquivos já gerados foram
convertidos (lidos sem o modo seguro, por serem gerados aqui, com só esse campo trocado) em vez de
recalculados, porque a tabela não muda. A execução rodou com a parte 2 ainda sem commit
(`git_dirty: true`, commit base `c106527`): o código que gerou as tabelas é o do commit seguinte, menos
essa correção dos metadados.

**Monografia:** Metodologia (desenho experimental: papel de cada imagem; reprodutibilidade).

## D010 — Calibração do limiar: LOO, regras e métricas (15/11/2026)

**Contexto:** `src/tcc/calibration.py` lê da tabela do D007 os scores de um sorteio de N imagens normais
e aplica as regras de limiar. Duas questões ficaram em aberto e foram decididas com o Gabriel: o que
fazer com N = 1 e qual α usar na regra conformal.

**Scores de um sorteio (`draw_scores`):**
- **Calibração:** o score LOO de cada imagem sorteada, com o banco das outras N − 1 (as rotações dela
  saem junto).
- **Demais consultas:** score com o banco do sorteio inteiro. As linhas do sorteio recebem NaN, porque
  estão no banco e teriam score perto de zero. O cálculo da taxa de alarme recusa NaN, para que uma
  imagem do banco nunca conte como normal por engano (comparações com NaN dão falso e virariam "sem
  alarme" em silêncio).
- A máscara de fundo vale também para os scores de calibração (D009).

**N = 1:** o LOO deixa o banco vazio, então não há score normal para calibrar.
- Opções: (a) sem ponto de operação para N = 1; (b) score da imagem contra um banco que a contém (dá
  zero, e o limiar zero marcaria tudo como defeito); (c) limiar emprestado de outro produto, o que quebra
  a premissa de calibrar só com o produto novo.
- Decisão: (a). N = 1 aparece só na curva FAR × defeitos não detectados. Consequência para o cadastro
  (Estágio 4): exigir no mínimo N = 2.

**Regras de limiar** (só com os N scores de calibração):
- **Máximo.**
- **Média + 3σ:** o baseline do MVTec AD 2, com σ amostral (`ddof=1`), a escolha usual para amostras
  pequenas. Exige N ≥ 2. Não tem garantia de FAR. Falta conferir no paper do MVTec AD 2 qual desvio o
  baseline usa.
- **Conformal (split):** o k-ésimo menor score, com k = ⌈(N + 1)(1 − α)⌉. Quando k > N, a regra
  devolve "impossível": N scores não bastam para garantir aquele α. A menor FAR garantível com N
  imagens é 1/(N + 1), que é a do máximo: 33% com N = 2, 17% com N = 5, 9% com N = 10 e 5% com N = 20.
- **α = 0,1** como ponto de operação. Na grade (2, 4, 5, 8, 10, 16, 20), a regra não existe para N < 9,
  coincide com o máximo em N = 10 e 16 e só difere em N = 20 (segundo maior score). Com α = 0,05 ela só
  existiria em N = 20. A regra é implementada para qualquer α, e a tabela "menor FAR garantível por N"
  entra como resultado.
- **Alarme quando o score é estritamente maior que o limiar.** Com a regra do máximo, a própria imagem
  de calibração com o maior score não conta como falso alarme.

**A garantia vale com o LOO, de forma conservadora.** A conformal clássica exige que os scores de
calibração e o da imagem nova sejam calculados da mesma forma. Aqui, a imagem nova é comparada com o
banco das N imagens, e cada imagem de calibração com o das outras N − 1, um banco menor. Como a
distância de um patch ao banco é um mínimo, um banco menor nunca diminui a distância, e a média do top
1% de distâncias maiores também não diminui. Logo, cada score LOO é maior ou igual ao score que a mesma
imagem teria contra o banco das outras N − 1 imagens mais a imagem nova, que é o score da conformal
exata. O k-ésimo menor score LOO fica então acima ou no mesmo nível do limiar exato, e
P(score de uma imagem normal nova > limiar) ≤ α continua valendo. O preço é um limiar um pouco mais alto que o necessário: mais defeitos não
detectados. O experimento mede quanto. Hipóteses: a garantia é em média sobre os sorteios (não para cada
sorteio; a dispersão entre seeds mostra a variação), e exige que as imagens normais de produção sejam
intercambiáveis com as do cadastro. Uma mudança de iluminação quebra essa hipótese, e é isso que o
experimento com o MVTec AD 2 testa.

**Verificação:** 15 testes novos em `tests/test_calibration.py`. Incluem o LOO comparado com o banco
montado sem a imagem (N = 2 e 3), a máscara, o k da conformal em casos conhecidos e contra aritmética
exata (frações) para N até 200, e a garantia por simulação (20.000 calibrações; a taxa observada bate
com 1 − k/(N + 1) a menos de 4 erros-padrão). Injeção de bugs (D008): 19 bugs. Na primeira rodada, 18
foram detectados. O que passou ("calibração só a partir de N = 3") mostrou que nenhum teste usava N = 2.
O teste foi estendido, e agora são 19 de 19.

**Monografia:** Metodologia (calibração do limiar e LOO); Fundamentação (conformal e o limite
1/(N + 1)); Discussão (garantia conservadora; N mínimo no cadastro; intercambiabilidade sob drift).

## D011 — Desenho do experimento de calibração e rastreamento com MLflow (15/11/2026)

**Contexto:** `src/tcc/fewshot.py` roda o experimento sobre as tabelas do D009, com a config
`configs/fewshot_calibration.yaml`.

**Decisões:**
- **Sorteios aninhados:** cada seed sorteia uma permutação de `train/good`, e cada N usa as N primeiras
  imagens dela. Imita um operador que acrescenta imagens ao cadastro, e a diferença entre dois N vem só
  das imagens acrescentadas, não de um sorteio novo, o que deixa a curva por N menos ruidosa.
  Alternativa descartada: um sorteio independente para cada N, que mistura o efeito de N com o acaso do
  sorteio.
- **Grade e repetições:** N = 1, 2, 4, 5, 8, 10, 16, 20 (pergunta de pesquisa e literatura) e 500 seeds
  (0 a 499) por categoria. A primeira execução, com 50 seeds, mostrou a FAR da regra do máximo em
  `screw` um pouco acima do limite teórico com N = 16 e 20 (5,1% contra 4,8%), dentro do erro
  estatístico de 50 sorteios. Como a execução leva segundos, as seeds subiram para 500, para que o erro
  estatístico fique bem abaixo das diferenças discutidas.
- **Papel de cada imagem em cada sorteio:** `calibration` (sorteada; score LOO), `train_heldout` (normal
  do treino não sorteada), `test_good` e `test_defect` (score com o banco do sorteio). As defeituosas só
  medem: os limiares dependem só dos scores de calibração.
- **Métricas por (categoria, N, seed, regra):** limiar, FAR em `train_heldout`, em `test_good` e nas
  duas juntas, e taxa de defeitos não detectados. As FARs são reportadas separadas porque as normais do
  treino e do teste podem não ter a mesma distribuição. Quando a regra conformal não tem limiar, a linha
  fica com NaN, e o "não existe" aparece na tabela. N = 1 não tem linha de métricas (D010), mas tem
  scores, que alimentam a curva FAR × defeitos não detectados.
- **AUROC por sorteio** no teste, só para comparar com a literatura e com a reprodução (que usava
  blocos fixos em vez de sorteios).
- **Todos os scores são salvos** (cerca de 3,1 milhões de linhas nas duas categorias, em
  `scores.csv.gz`, comprimido), não só as métricas. Uma regra nova ou a curva por limiar saem desse
  arquivo, sem rodar de novo.
- **Conferência da tabela:** o experimento recusa uma tabela calculada com outro modelo, resolução,
  rotação ou máscara que a da config.
- **MLflow 3.18.0** (fixado com `==`), adiado desde o D006. Uma execução vira um run: a config e o
  commit como parâmetros, a média e o desvio entre seeds de FAR e taxa de defeitos não detectados por
  (categoria, regra, N) e o AUROC médio como métricas, e a pasta da execução (CSVs, config,
  metadados) como artefatos. O MLflow 3.18 grava por padrão num SQLite (`mlflow.db`) na pasta em que o
  comando é executado. O banco e os artefatos foram fixados em `outputs/mlflow/`, fora do Git, porque os
  artefatos incluem scores de imagens do dataset (D002). A pasta da execução continua sendo a fonte
  primária, e o MLflow é o índice para comparar execuções.

**Verificação:** `tests/test_fewshot.py` roda o experimento numa tabela sintética: sorteios aninhados e
diferentes entre seeds, cada imagem uma vez por sorteio, só imagens de treino sorteadas, N = 1 sem
limiar, métricas recalculadas a partir da tabela de scores, conformal sem limiar como NaN, AUROC com os
defeitos como classe positiva, resumo do MLflow e recusa de tabela com outra configuração. Teste de
vazamento: afastar muito as imagens defeituosas muda a taxa de defeitos não detectados, mas nenhum
limiar nem nenhuma FAR. Injeção de bugs (D008): 17 bugs no `fewshot.py` (sorteios independentes ou
iguais entre seeds, imagens de teste sorteadas, FAR medida nas imagens de calibração, limiar calculado
com defeitos ou com todo o treino, AUROC invertido, N = 1 com limiar, entre outros), 17 detectados.

**Consequência (execução `outputs/fewshot/20261115-164716`, commit `f1cac14`, sem mudanças pendentes,
500 seeds, 0,9 min):**
- **A garantia se confirmou.** A FAR média do máximo ficou abaixo de 1/(N + 1) em todos os N nas duas
  categorias. Em `screw`, N = 20: 4,42% ± 0,21 (erro-padrão) contra 4,76%. O excesso visto com 50 seeds
  (5,1%) era ruído. A conformal com α = 0,1 em N = 20 deu 8,4% (`bottle`) e 8,6% (`screw`), contra
  9,5% nominais.
- **A garantia é em média, não por cadastro.** O percentil 90 da FAR do máximo com N = 5 é 31%
  (`bottle`) e 27% (`screw`), contra uma média de 13% e 11%. Um cadastro individual pode ter uma FAR
  bem acima da média, e isso justifica monitorar a taxa de alarmes por produto e recalibrar com os
  rótulos da revisão humana.
- **A taxa de defeitos não detectados do máximo não cai com N em `screw`** (22,4% com N = 5 e 26,8%
  com N = 20), embora o AUROC suba de 93,3 para 95,0. A regra do máximo persegue uma FAR de cerca de
  1/(N + 1), que diminui com N, então o ponto de operação desliza para menos alarmes. Comparar N com a
  mesma FAR muda o quadro: com FAR perto de 8%, a taxa cai de 24,2% (máximo, N = 10) para 14,7%
  (conformal, N = 20). A comparação justa entre valores de N é a curva FAR × defeitos não detectados.
- **Média + 3σ** foi a regra mais conservadora nas duas categorias: menor FAR (2,0% em `screw` com
  N = 20) e mais defeitos não detectados (33,5%; 51,8% com N = 2). Sem garantia teórica, mas sem o
  excesso de falso alarme relatado no MVTec AD 2.
- **`bottle` é quase trivial** (AUROC ≥ 99,8; menos de 1% de defeitos não detectados com o máximo), e o
  custo da calibração ali é só a FAR. **`screw` concentra o atrito** entre benchmark e fábrica: o
  percentil 90 da taxa de defeitos não detectados do máximo fica entre 40% e 57%.
- **FAR no treino e no teste** ficaram próximas (diferença de até 2 pontos), o que apoia a hipótese de
  intercambiabilidade.
- **AUROC com sorteios aleatórios**, em `screw`: 90,2 / 91,8 / 93,0 / 93,9 / 94,7 (N = 1/2/4/8/16).
  Paper: 93,2 / 93,5 / 92,7 / 93,5 / 94,7. Com N = 1, o sorteio aleatório varia mais (desvio de 3,1)
  que os blocos fixos do paper.

**Monografia:** Metodologia (desenho experimental, sorteios, métricas; rastreamento de experimentos).

## D012 — Apresentação dos resultados e curva FAR × defeitos não detectados (15/11/2026)

**Contexto:** notebooks de resultados do Estágio 3 sobre a execução `20261115-164716` (D011).

**Decisões:**
- **Dois notebooks curtos:** `04_calibration_rules` (limite teórico, tabelas por regra, FAR contra o
  limite, dispersão entre cadastros) e `05_far_miss_curve` (AUROC, curva, custo da calibração, tipos de
  defeito). O código compartilhado (curva, estilo, cores) fica em `src/tcc/results.py`, com testes. Os
  notebooks só leem os CSVs da execução.
- **Curva FAR × defeitos não detectados com o limiar ideal:** para cada FAR f, o menor limiar com no
  máximo ⌊f·n⌋ normais acima dele (`miss_at_far`). A curva de cada N é a média das curvas dos 500
  sorteios, com as normais não sorteadas e os defeitos do teste, sem as imagens de calibração. Esse
  limiar olha os defeitos, então **é só avaliação**: é a referência contra a qual as regras, que nunca
  veem defeitos, são medidas. A diferença entre a regra e a curva, na mesma FAR, é o "custo de calibrar
  sem defeitos". Ela inclui também a variação do limiar entre cadastros.
- **Comparar N pela curva, não pela taxa de defeitos não detectados de uma regra.** Cada regra escolhe
  um ponto de operação diferente para cada N (o máximo persegue cerca de 1/(N + 1)), e comparar só a taxa
  mistura a melhora do detector com o deslocamento do ponto de operação.
- **Figuras** em `outputs/figures/` (`04_far_vs_bound.png`, `04_spread_max_rule.png`,
  `05_far_miss_curve.png`), com rótulos em português. Cores da paleta de referência validadas para
  daltonismo: três cores categóricas para as regras, sempre com marcador próprio e legenda, e uma rampa
  de azul para N. A rampa de 8 tons falhou na separação entre passos, então a curva mostra só os N da
  pergunta de pesquisa (1, 2, 5, 10, 20), e os demais ficam nas tabelas.

**Verificação:** `tests/test_results.py`, com a curva num exemplo calculado à mão, a FAR nunca acima do
alvo (com empates e com o erro de float de 0,29 × 100) e a média entre sorteios sem as imagens de
calibração. Injeção de bugs: 6. Na primeira rodada, 5 foram detectados. O que passou (normais do teste
fora da curva) mostrou um exemplo em que elas não definiam o limiar. O exemplo foi corrigido, e agora
são 6 de 6. Incidente: uma mutação ficou gravada no arquivo porque a restauração usou `git checkout`
num arquivo ainda fora do Git. Foi revertida e conferida, e a injeção de bugs passou a restaurar sempre
a partir de uma cópia em memória.

**Achados novos:**
- **Mais imagens melhoram o detector**, embora a regra do máximo não mostre isso: em `screw`, com o
  limiar ideal e FAR de 5%, os defeitos não detectados caem de 32,4% (N = 1) para 16,1% (N = 20).
- **Custo de calibrar sem defeitos em `screw`:** 8,5 a 14,7 pontos no máximo, 3,2 a 9,4 na conformal
  (o menor, em N = 20, com o segundo maior score) e 6,3 a 28,7 na média + 3σ. Em `bottle`, até 1 ponto.
- **As falhas de `screw` se concentram em `manipulated_front` (52–61% não detectados com o máximo) e
  `thread_side` (27–35%)**, que são deformações de forma. Não é a escala do patch: a 672 px os defeitos
  de `screw` não ficam diluídos (notebook 02). Hipótese: o aumento por rotação (preset "agnostic") faz
  uma ponta deformada parecer uma parte normal vista de outro ângulo. Testada e refutada no D013.

**Monografia:** Resultados (tabelas, as três figuras, tipos de defeito); Discussão (custo da calibração,
comparação justa entre N, limite do detector em `screw`).

## D013 — Ablação da rotação em `screw`: hipótese refutada (15/11/2026)

**Problema:** `manipulated_front` (ponta deformada) é o defeito que mais passa em `screw` (D012).
Hipótese: o aumento por rotação das referências esconde o defeito. O CLAUDE.md já alertava que a
rotação pode mascarar defeitos de rotação.

**Teste:** o mesmo experimento em `screw` sem rotar as referências
(`configs/fewshot_screw_norotation.yaml`): tabela nova em `outputs/distances/vits14_672_norotation`
(5,0 min) e experimento `outputs/fewshot/20261115-171240` (500 seeds). Modelo, resolução, máscara,
sorteios e regras iguais aos do D011, então a rotação é a única diferença. Comparação na mesma FAR (5%),
com o limiar de cada sorteio fixado só pelas normais (`miss_at_far`). Análise no notebook
`06_rotation_ablation`. As duas execuções rodaram com mudanças não commitadas (os notebooks e o
`results.py` da parte 5, e esta config), mas o código que gera as tabelas e o experimento
(`distances.py`, `fewshot.py`) é o do commit `1a62906`.

**Resultado:** refutada.
- Sem rotação, `manipulated_front` passa **mais**: 62,8% contra 52,4% (N = 20) e 73,2% contra 57,0%
  (N = 10). O score médio dele fica 1,22 vez o das normais sem rotação e 1,26 vez com rotação. A rotação
  não reduz a separação.
- **Todos os tipos pioram**, e o total de defeitos não detectados com FAR de 5% sobe de 16% para 33%
  (N = 20) e de 32% para 84% (N = 1). AUROC: de 95,0 para 90,0 (N = 20) e de 90,2 para 63,5 (N = 1).
- Causa: sem rotação, um parafuso **normal** em outro ângulo não encontra vizinho no banco (o score
  médio das normais sobe de 0,11 para 0,15). Isso confirma a análise exploratória (o parafuso aparece
  em qualquer ângulo, notebook 03).

**Consequência:** a rotação fica, e é indispensável para objetos que giram. O alerta de que ela
mascararia defeitos não se confirmou para nenhum tipo de defeito de `screw`. A dificuldade do
`manipulated_front` tem outra causa, que fica em aberto: a ponta deformada muda pouco os embeddings do
DINOv2 (score 26% acima das normais, contra 96% em `scratch_neck`). Próximo passo possível: mapas de
calor desses exemplos. Para o cadastro (Estágio 4): a rotação das referências deve ser configurada por
produto, ligada para peças que giram. Isso pode virar uma checagem do cadastro, com a variação de
orientação medida nas próprias imagens normais.

**Monografia:** Resultados (ablação); Discussão (a rotação como requisito de peças que giram; uma
hipótese testada e descartada; limite do detector em deformações de forma).

## D014 — Revisão dos notebooks de resultados: leitura do "custo" e evidência da ablação (15/11/2026)

**Contexto:** revisão dos notebooks 04 a 06 (D012 e D013) antes de usá-los na monografia. Os números
estavam certos (recalculados com código independente a partir do `scores.csv.gz`). Os problemas eram de
interpretação. Esta entrada corrige a leitura do D012 e reforça a evidência do D013, sem apagá-los.

**Problemas e decisões:**
- **O "custo de calibrar sem defeitos" do D012 media outra coisa.** Ele comparava o ponto médio da regra
  (FAR média, taxa média) com a curva média. Mas, em cada cadastro, qualquer limiar cai sobre a curva
  daquele cadastro, e a FAR da regra varia muito entre cadastros (em `screw` com N = 5, de 1% a 27% entre
  os percentis 10 e 90). Como a curva é convexa, a média de pontos espalhados sobre ela fica acima dela,
  mesmo que cada limiar seja ideal. Decisão: separar a distância em duas parcelas
  (`results.rule_against_ideal`, seção 4 do notebook 05). A **parcela do limiar** compara a regra com o
  limiar ideal na FAR que ela obteve **no mesmo sorteio**; a **parcela da variação** é o resto. Em
  `screw` com o máximo: 1,7 a 4,2 pontos do limiar e 5,1 a 12,6 da variação (total de 8,5 a 14,7, como no
  D012). Na conformal com N = 20: 0,7 e 2,5. Consequência para a discussão: a parcela maior depende da
  estabilidade do limiar entre cadastros, não de conhecer defeitos. O nome "custo de calibrar sem
  defeitos" foi abandonado.
- **A tabela por tipo de defeito do notebook 05 comparava N pela regra do máximo**, o que o próprio
  notebook desaconselha: por ela, o `manipulated_front` parecia piorar com N (de 52% para 61%).
  Decisão: a tabela principal passa a usar FAR fixa de 5% (`results.by_defect_type`), em que ele
  melhora (de 67% com N = 1 para 52% com N = 20). A tabela no limiar do máximo fica como segunda,
  identificada como o ponto de operação.
- **A evidência do D013 era ambígua.** O `manipulated_front` já partia de uma taxa alta, e em termos
  relativos era o tipo que menos piorava sem rotação (efeito teto), o que permitiria ler um
  mascaramento parcial. A razão entre scores médios (1,26 contra 1,22) é fraca. Decisão: acrescentar o
  AUROC por tipo de defeito contra as normais não sorteadas, que não depende de limiar. Sem rotação, o
  do `manipulated_front` cai de 87,0 para 80,5 (N = 20, a maior queda entre os tipos) e de 83,1 para
  68,2 (N = 5). A conclusão do D013 se mantém, agora com uma medida sem efeito teto.
- **Hipótese rival testada e descartada: a máscara de fundo corta a ponta deformada.**
  `results.defect_share_in_foreground` cruza a máscara por PCA com as máscaras de `ground_truth/`: nas
  119 imagens defeituosas de `screw`, pelo menos 95,5% da área do defeito fica em patches de primeiro
  plano. Ficam em aberto duas explicações para o `manipulated_front`: o DINOv2 muda pouco os embeddings
  da ponta deformada, ou muda em poucos patches e a média do top 1% dilui.
- **Afirmações ajustadas nos resumos:**
  - Notebook 04: saiu "não repetiu o excesso de alarmes relatado no MVTec AD 2", que não estava
    verificado. No lugar, a diferença declarada: aqui a média + 3σ é aplicada ao score da imagem; lá, o
    limiar vem dos valores por pixel. Entraram a FAR separada por fonte das normais (o protocolo pede) e
    a ressalva de que as barras de erro medem a variação entre sorteios das mesmas imagens, não a
    incerteza sobre um produto novo.
  - Notebook 06: o alerta do CLAUDE.md sobre a rotação trata de defeitos de orientação (como
    `transistor/misplaced`), que `screw` não tem. O teste não o avalia, e o alerta continua valendo.
    Entrou o achado de que uma imagem com rotação (AUROC de 90,2) vale cerca de vinte sem rotação (90,0).
- **Figura da curva:** o N de cada ponto da regra do máximo passou a ser escrito acima do ponto. Só o tom
  de azul não bastava para casar o ponto com a legenda.

**Verificação:** cinco testes novos em `tests/test_results.py`, com exemplos calculados à mão (AUROC
contra o do scikit-learn com empates, tipos de defeito, as duas parcelas, fração do defeito na máscara).
Injeção de bugs (D008): 16. Na primeira rodada, 14 foram detectados. Os dois que passaram (sorteios
trocados entre seeds; grade transposta) mostraram exemplos de teste simétricos demais: os dois sorteios
tinham os mesmos scores, e a grade era quadrada. Os exemplos foram corrigidos, e agora são 16 de 16. Os
três notebooks foram reexecutados sem erro, e os números dos resumos foram conferidos contra as saídas.
A reexecução usou `uv run --with nbconvert`, sem acrescentar dependência ao projeto.

**Consequência:** o notebook 06 passa a ler também a tabela de distâncias e as máscaras do dataset
(seção 5), além dos CSVs. As execuções analisadas são as mesmas (`20261115-164716` e `20261115-171240`):
nada foi rodado de novo, só a análise mudou.

**Monografia:** Resultados (tabela das duas parcelas; tipos de defeito com FAR fixa; AUROC por tipo na
ablação); Discussão (estabilidade do limiar entre cadastros como o problema central da calibração com
poucas imagens; hipóteses descartadas para o `manipulated_front`).

## D015 — MVTec AD 2 `vial`: dados e análise exploratória para o experimento de iluminação (15/11/2026)

**Contexto:** cenário `vial` (0,77 GB) baixado pelo Gabriel da página oficial da MVTec (formulário e
aceite da licença CC BY-NC-SA 4.0).

**Dados:**
- O arquivo foi extraído com uma pasta a mais (`vial/vial/...`), que foi movida para
  `data/mvtec_ad_2/vial/`, o caminho do README.
- **A pendência da pesquisa bibliográfica ("os nomes do TEST_public indicam a luz?") se resolveu:**
  indicam. Os arquivos são `<frasco>_<luz>.png`, e o `test_public` fotografa **cada frasco sob as 7
  luzes** (`regular`, `overexposed`, `underexposed`, `shift_1` a `shift_4`). O treino (291) e a
  validação (41) têm só a luz `regular`. O plano B (Eyecandies ou perturbações sintéticas) não é
  necessário.
- `test_private` e `test_private_mixed` (276 cada) não têm rótulos e ficam fora do índice
  (`index_mvtec_ad_2` em `src/tcc/data.py`, com as colunas `lighting` e `object`; testes em
  `tests/test_data_2.py`, incluindo o desenho pareado).

**Análise exploratória** (notebook `07_vial_overview`):
- `underexposed` escurece (brilho −22,7 em 255), `overexposed` clareia (+7,8), e as quatro `shift`
  quase não mudam o brilho médio (+0,2 a +2,4): mudam reflexos e sombras.
- O frasco fica fixo no plano da imagem (correlação entre pares de 0,90; contorno nítido na média), mas
  a etiqueta muda de posição: leitura da figura, o frasco gira em torno do próprio eixo.
- Nenhum defeito fica diluído a 448 ou 672 px (área mediana de 1,1% da imagem). Grade a 672 px: 48 × 65.
- A máscara de fundo por PCA cobre o frasco, a tampa e a barra do suporte, com 40,5% a 43,0% de
  primeiro plano nas 291 normais de treino.

**Problema de protocolo encontrado na revisão (Fable):** a primeira versão deste registro justificava a
máscara com "mantém 100% da área de todos os 105 defeitos" e com a estabilidade nas luzes do teste.
Usar imagens defeituosas (ou de teste) para escolher uma configuração fere o protocolo. Corrigido: a
seção 6 do notebook 07 separa a base da decisão (normais de treino, 6a), uma observação (normais do
teste por luz, 6b) e uma validação posterior declarada como tal (defeitos, 6c).

**Limitação:** só **5 frascos normais** por luz no teste. Num único sorteio, a FAR de uma luz só pode
ser 0%, 20%, 40%... Os sorteios variam o banco e o limiar, mas não acrescentam frascos. A unidade de
análise são os 5 frascos, não os sorteios: com 5 pares, nenhum teste estatístico tem poder.

**Decisões** (tomadas com o Gabriel, revisadas pelo Fable, registradas antes de olhar qualquer score do
teste; todas se apoiam só em imagens normais de treino ou validação):
- **Continuar só com o `vial`.** Outros cenários têm mais normais no teste público (Can 72, Wall Plugs
  60, Walnuts 60; Tabela IV do paper do MVTec AD 2), mas cada um custa um download e uma análise a mais,
  e o Estágio 4 está atrasado. Fica como extensão possível.
- **Medidas, além da FAR por luz:** o aumento pareado do score de cada frasco da luz `regular` para cada
  luz nova, também nos 15 frascos defeituosos (20 objetos para a pergunta "quanto a luz desloca o
  score"), e a probabilidade de alarme de cada frasco normal ao longo dos sorteios. Reportar tamanho de
  efeito, sem p-valor.
- **Rotação das referências desligada.** O frasco fica fixo no plano da imagem nas normais de treino, e
  a rotação no plano não reproduz o giro em torno do eixo vertical (regra do D013).
- **Máscara ligada, com uma comparação sem máscara.** A máscara entra só depois da busca, então os dois
  casos saem da mesma tabela.
- **Normais de referência (luz do treino):** treino não sorteado, validação (41) e os 5 frascos do teste
  na luz `regular`, com a FAR separada por fonte, como no notebook 04.
- **Conjuntos privados incluídos** como consultas sem rótulo (decisão de 15/11, ver D016).

**Monografia:** Metodologia (dados do MVTec AD 2 e desenho pareado); Limitações (5 frascos normais por
luz).

## D016 — Experimento de iluminação no `vial` (15/11/2026)

**Implementação** (o código do MVTec AD continua idêntico; as tabelas de `bottle` e `screw` passam no
teste lento contra a reprodução):
- `index_mvtec_ad_2(include_private=True)` acrescenta `test_private` e `test_private_mixed` com
  `defect = "unknown"`: podem conter defeitos e nunca contam como normais.
- `distances.py`: as consultas são o treino seguido de todos os outros splits. As features são extraídas
  em blocos de 32 imagens (as 1.024 imagens de 1400 × 1900 não cabem decodificadas de uma vez com
  folga). O nome da imagem passa a ser contado a partir da pasta da categoria, porque os arquivos
  privados ficam um nível mais raso. A tabela guarda a luz e o número do objeto.
- `fewshot.py`: grupos por papel (`query_groups`). As métricas oficiais (FAR por fonte, defeitos não
  detectados, AUROC) usam só a luz do treino, e as outras luzes e os conjuntos sem rótulo ficam nos
  scores para a análise. A máscara pode ser desligada (`--no-masks`) sobre a mesma tabela.
- `results.py`: `lighting_alarms` (probabilidade de alarme por imagem e luz) e `paired_shift` (mudança
  do score do mesmo objeto, da luz `regular` para as outras).
- Verificação: testes novos em `test_data_2`, `test_distances`, `test_fewshot` e `test_results` (86
  rápidos no total). Injeção de bugs: 21. Três passaram na primeira rodada e mostraram exemplos de teste
  fracos (normais da validação que nunca alarmavam; nenhum score igual ao limiar; um sorteio sem limiar
  num frasco que não alarma). Os exemplos foram corrigidos. Resta uma mutação equivalente (filtrar as
  imagens de calibração, que o agrupamento já descarta), e as outras 20 são detectadas.

**Execução:** tabela `outputs/distances/vits14_672_lighting/vial.pt` (1.024 consultas × 291 referências
× 3.120 patches, 3,5 GB, 12,2 min). Experimentos `outputs/fewshot/20261115-183214` (com máscara) e
`20261115-183306` (sem máscara), 500 seeds. As três execuções rodaram com o código desta entrada ainda
sem commit (`git_dirty: true`, commit base `de85ccb`). `distances.py` e `fewshot.py` não mudaram depois
das execuções, então o commit que fecha esta etapa contém o código que gerou os números. Análise no
notebook `08_lighting_vial`.

**Resultados** (tamanhos de efeito em 5 frascos normais e 15 defeituosos; regra do máximo):
- **Na luz do treino, os achados de N se repetem:** FAR abaixo de 1/(N + 1) em todos os N (4,2% contra
  4,8% com N = 20). Só nas 41 normais da validação ela passa um pouco do limite (6,4% contra 4,8% com
  N = 20). Não foi testado se a validação difere do treino.
- **O detector é mais fraco que no MVTec AD:** AUROC de 83,9 a 92,9, e cerca de 48% dos defeitos passam
  na própria luz do treino.
- **`shift_1` e `shift_4` quebram o limiar:** FAR de 23% a 31% em todos os N (com N = 20: 30,8% e 24,4%,
  contra 1,4% na luz `regular`), que não cai com N. Na conformal com N = 20: 68,9% e 61,2%. Todos os 5
  frascos disparam. As outras quatro luzes ficam dentro do limite com a máscara (1,8% a 4,4% com N = 20).
- **A luz desloca o score das normais muito mais que o dos defeitos:** sob `shift_1`, +29,7% contra
  +6,6%; sob `shift_4`, +27,4% contra +4,1%. A luz nova faz frascos normais parecerem anômalos.
- **A máscara protege contra a exposição:** sem ela, a FAR sob `underexposed` vai a 60% (N = 20, contra
  4,4%). Contra `shift_1` e `shift_4` ela não faz diferença: a mudança está no próprio frasco.
- **No fluxo sem rótulos, a taxa de alarmes muda pouco:** de 43–44% (luz do treino) para 46–50% (luzes
  misturadas). Os conjuntos têm 198 defeituosas em 276 (Tabela IV do paper), que alarmam em qualquer luz.

**Consequências:**
- **H2 confirmada para duas das seis luzes.** O limiar calibrado no cadastro não sobrevive a qualquer
  mudança de luz, e acrescentar imagens da mesma luz não resolve. Para a produção, isso significa
  recalibrar (ou recadastrar) quando a luz muda, e por isso a mudança precisa ser detectada.
- **Para o Estágio 5:** a taxa de alarmes sozinha é um sinal fraco quando há muitos defeitos. Devem ser
  mais sensíveis a distribuição dos scores ou os embeddings (a testar), conforme o CLAUDE.md já previa.
- **Para o cadastro (Estágio 4):** a máscara de fundo é uma defesa barata contra mudanças de exposição e
  pode virar padrão quando cobre o produto nas normais de treino (critério do D015).

**Monografia:** Resultados (iluminação: tabela por luz, figura `08_far_by_lighting.png`, deslocamento
pareado, máscara); Discussão (por que mais imagens não protegem contra a luz nova; monitoramento);
Limitações (5 frascos; uma só categoria do MVTec AD 2).

## D017 — Revisão externa dos resultados do Estágio 3 (20/11/2026)

**Contexto:** o Gabriel pediu a outro assistente (Astra) uma revisão dos notebooks 04 a 08 antes da
escrita. Cada ponto foi conferido aqui contra os CSVs e as tabelas salvas. Esta entrada corrige leituras
do D012, do D014 e do D016, sem apagá-las. Nenhum experimento foi rodado de novo.

**Pontos aceitos e corrigidos:**
- **A curva FAR × defeitos não detectados não "olha os defeitos"** (D012, D014). `miss_at_far` fixa o
  limiar só pelas normais não sorteadas, e esse limiar é também o de menos defeitos não detectados
  naquela FAR, porque um limiar menor nunca deixa passar mais defeitos. Continua sendo só avaliação, mas
  pelo motivo certo: usa centenas de normais que a fábrica não tem no cadastro. Corrigidos a docstring
  de `results.py` e o notebook 05.
- **A "parcela da variação" do D014 misturava dois efeitos.** Cada sorteio tem a sua própria curva, e o
  D014 atribuiu a diferença inteira à convexidade da curva média, sem medir. `rule_against_ideal` passa a
  separar três parcelas: **limiar** (a regra contra a curva do próprio sorteio, na mesma FAR),
  **sorteio** (a curva do sorteio contra a curva média, na FAR daquele sorteio) e **dispersão** (a curva
  média lida na FAR de cada sorteio contra a lida na FAR média). Em `screw` com o máximo: 1,7 a 4,2 de
  limiar, de −3,2 a −4,8 de sorteio e 9,9 a 16,1 de dispersão (total de 8,5 a 14,7, sem mudança). A
  parcela de sorteio é negativa em todas as regras e categorias: na FAR que obtêm, os sorteios ficam
  abaixo da curva média. A causa não foi investigada. A conclusão do D014 se mantém: a maior parte da
  distância vem da dispersão da FAR entre cadastros, não do limiar dentro de cada um.
- **"Nenhuma regra garante FAR menor que 1/(N+1)" era amplo demais** (notebook 04). O correto: entre os
  limiares escolhidos entre os N scores, e sem suposições sobre a distribuição deles, nenhum garante
  menos. Outras regras podem ter FAR menor sem garantia, e um limiar que nunca dispara tem FAR zero e
  deixa passar todos os defeitos. A precisão importa porque o cadastro vai mostrar a garantia ao
  operador.
- **Faixa de FAR sob `shift_1` e `shift_4`** (D016, notebook 08, CLAUDE.md): era "23% a 31%"; com
  N = 8, `shift_4` dá 21,6%. Fica "22% a 31% em todos os N". E o aumento de FAR não é o mesmo que passar
  do limite: com N = 2 as duas luzes sobem a FAR (27,3% e 26,1% contra 16,7%), mas ficam abaixo de
  33,3%; passam do limite a partir de N = 4.
- **Os conjuntos privados mostram as mesmas cenas.** Segundo o paper do MVTec AD 2, o misto reapresenta
  as cenas do regular com a luz sorteada por imagem. Conferido: 38 imagens são idênticas byte a byte nos
  dois conjuntos, nenhuma com o mesmo número de arquivo. Corrige a frase "as imagens não são pareadas"
  do notebook 08: as cenas se repetem, mas não dá para parear pelo número. A comparação das taxas
  agregadas continua válida. Os rótulos de cada imagem são privados; só a proporção é publicada.
- **`check_table` não conferia `include_private`.** Uma tabela do `vial` sem os conjuntos privados seria
  aceita por uma config que os pede, e a análise do fluxo sem rótulos sairia vazia sem aviso. Corrigido;
  as tabelas do MVTec AD, salvas antes da chave existir, contam como sem conjuntos privados. As quatro
  tabelas salvas passam na checagem contra as suas configs. Não afetou as execuções revisadas.

**Ponto aceito em parte: a máscara e os defeitos não detectados.** A revisão observou que, sob
`underexposed` com N = 20, tirar a máscara leva a FAR de 4,4% para 60,0% e os defeitos não detectados
de 46,9% para 18,3%, e propôs tratar isso como custo da máscara. Os números conferem, mas a leitura não:
sem a máscara, a luz escura sobe o score de todas as imagens, e contra o limiar da luz do treino quase
tudo alarma. É um deslocamento do ponto de operação, não uma detecção melhor. O AUROC dentro da própria
luz, que não depende do limiar (`results.auroc_by_lighting`), mostra o contrário: 88,8 com a máscara e
81,8 sem ela. Com a máscara, os defeitos não detectados sob `underexposed` ficam como na luz `regular`
(46,9% contra 47,8%). A sugestão de mostrar as duas taxas foi aceita: a seção 7 do notebook 08 passa a
trazer FAR, defeitos não detectados e AUROC por luz, com e sem máscara. A decisão do D015 (máscara
ligada) se mantém. Ressalva: o AUROC por luz usa só 5 frascos normais.

**Verificação:** testes novos para `auroc_by_lighting`, para a parcela de sorteio de
`rule_against_ideal` e para `include_private` em `check_table` (89 testes rápidos). Injeção de bugs
(D008): 8, todos detectados depois de um exemplo de teste ser corrigido (com os sorteios no mesmo
nível, juntar os dois sorteios no AUROC dava o mesmo resultado). Os notebooks 04, 05 e 08 foram
reexecutados sem erro, e os números dos resumos foram conferidos contra as saídas.

**Monografia:** Resultados (decomposição em três parcelas; FAR, defeitos não detectados e AUROC por luz
com e sem máscara); Fundamentação (enunciado preciso da garantia conformal); Metodologia (conjuntos
privados como fluxo sem rótulos).

## D018 — Cadastro de produto (Estágio 4) (20/11/2026)

**Contexto:** o cadastro transforma um sorteio dos experimentos num processo de fábrica. O operador
fotografa N peças boas de um produto novo, e o sistema confere as fotos, monta o banco, calibra o limiar
e registra uma versão. Nenhuma imagem com defeito entra em nenhum passo. Código em
`src/tcc/onboarding.py`, config em `configs/onboarding.yaml`, testes em `tests/test_onboarding.py`.
As três recomendações abaixo (limiar alto, validação enxuta, critério como aviso) foram aprovadas pelo
Gabriel.

**Validação das imagens.** Cada imagem recusada sai no relatório com o motivo:
- **ilegível;**
- **tamanho diferente do mais comum**, porque o banco precisa de uma única grade de patches;
- **menor lado abaixo da resolução do modelo** (672 px), porque ampliar não cria o detalhe que a câmera
  não captou;
- **desfoque**, quando a variância do Laplaciano fica abaixo de 0,5 da mediana das imagens;
- **duplicata quase exata de uma imagem mais nítida.** O critério é a diferença absoluta média entre
  miniaturas 64 × 64 em cinza, abaixo de 1,0 nível. Uma duplicata tira a permutabilidade em que a
  garantia se apoia e baixa os scores LOO das duas cópias, o que baixa o limiar. O desfoque é checado
  antes, e as duplicatas são resolvidas da imagem mais nítida para a menos nítida: de um grupo de quase
  duplicatas fica a mais nítida, e o resultado não depende da ordem dos arquivos (ver a revisão no fim
  desta entrada).

Os dois limiares foram fixados só nas normais de treino de `bottle`, `screw` e `vial`:
- **Duplicatas:** normais diferentes ficam a 1,4 nível ou mais; uma cópia regravada em JPEG
  (qualidade 80) ou com ruído (σ = 3) fica a 0,9 ou menos. A margem é estreita, e é uma limitação.
- **Desfoque:** a pior razão entre a nitidez de uma normal e a mediana do seu sorteio foi 0,67 (N de 2 a
  20, 200 sorteios por N); um desfoque gaussiano 3 × 3 dá de 0,10 a 0,23.
- **Conferência:** nenhuma das 820 normais de treino é recusada (teste lento), nem as 41 da validação do
  `vial`, que não entraram na escolha.

**Opções descartadas na validação:**
- Distância DINOv2 entre pares para achar duplicatas. A mesma foto com ruído ou deslocada 3 px ficou
  tão longe quanto outra peça (0,40 contra 0,18 em `bottle`).
- Limiar absoluto de nitidez, que muda de produto para produto. O relativo tem uma limitação
  declarada: não pega um lote todo desfocado.
- Detecção de imagem fora da distribuição, deixada fora por escopo.

**Calibração:** a mesma conta dos experimentos, com distâncias por par (D007) e `draw_scores` (D010).
Com as 5 imagens do sorteio 0, o cadastro reproduz os scores LOO da tabela de `bottle`, `screw` e
`vial`, com diferença relativa 0,0 (teste lento). O que foi medido nos 500 sorteios vale para o código
de produção. N < 2 é recusado: sem LOO não há limiar.

**Decisão com dois limiares:**
- **Limiar baixo:** o máximo dos scores LOO, cuja FAR média entre cadastros é no máximo 1/(N+1).
- **Limiar alto:** o baixo mais a amplitude dos scores LOO (máximo − mínimo). É uma heurística: só com
  normais nada diz quão acima delas fica um defeito.
- **Alternativa descartada:** um múltiplo fixo do limiar baixo, que não se adapta à dispersão do
  produto.

A regra foi fixada antes de qualquer medição e não foi ajustada depois. Medida a seguir nos 500
sorteios do D011, só como avaliação:

| Categoria, N = 10 | OK | Revisão | Defeito |
|---|---|---|---|
| `screw`, normais | 92,4% | 6,7% | 0,9% |
| `screw`, defeituosas | 24,2% | 39,2% | 36,7% |
| `bottle`, normais | 92,8% | 4,8% | 2,5% |
| `bottle`, defeituosas | 0,9% | 10,6% | 88,4% |

- **Normais:** a faixa de revisão tira dos alarmes automáticos a maior parte da FAR do limiar baixo.
  Os 7,6% de `screw` caem para 0,9% de rejeição direta, ao custo de 6,7% das normais irem para um
  humano.
- **Defeitos:** os que recebem OK automático não mudam, porque continuam sendo os abaixo do limiar
  baixo. A taxa final de defeitos liberados pela linha soma a eles os que a revisão humana aprovar por
  engano, e o experimento não mede as decisões humanas.
- **Efeito de N:** com N maior, a faixa se alarga. Em `screw`, a amplitude média dos scores LOO vai de
  0,022 para 0,056, enquanto o limiar baixo cai de 0,186 para 0,134 e o alto cai menos. A rejeição
  direta de defeitos cai de 55,9% (N = 2) para 30,6% (N = 20), e a revisão sobe de 15,4% para 42,7%.
  Com N = 2 a faixa é estreita e instável (desvio-padrão da amplitude de 0,018), e protege pouco: 9,3%
  das peças boas de `screw` são rejeitadas direto.
- **Dispersão entre cadastros:** no percentil 95 dos sorteios, a rejeição direta de peças boas é de 50,0%
  em `screw` com N = 2, 9,3% com N = 5, 3,4% com N = 10 e 1,2% com N = 20. Os valores de `bottle` são
  46,3%, 19,2%, 11,5% e 4,3%.
- **Iluminação** (`vial`, N = 10): sob `shift_1` e `shift_4`, 25,7% e 22,6% das peças boas vão para
  revisão e só 0,8% são rejeitadas direto. A mudança de luz aparece como um salto na taxa de revisão, um
  sinal para o monitoramento. A ressalva é que há só 5 frascos normais.
- Detalhes, figura e conferência com o `metrics.csv` no notebook `09_review_band`; a função é
  `results.review_bands`, que usa a mesma `review_thresholds` do cadastro.

**Critério mínimo, como aviso (não bloqueia o registro):**
- **Garantia acima da meta:** 1/(N+1) acima de `target_far` (10%, o α dos experimentos). O aviso
  diz quantas imagens faltam, por exemplo "enroll at least 9 images".
- **Máscara suspeita:** fração de primeiro plano fora de 10% a 90% em alguma imagem, sinal de que a
  máscara não achou o produto. Nas normais de treino ela fica entre 34% e 45% (D015).

A garantia é uma média entre cadastros: num cadastro isolado a FAR pode ficar bem acima dela (D014). Ela
também exige que as peças boas futuras sejam permutáveis com as imagens aceitas (D010). O relatório
(`guarantee_condition`) e a mensagem ao operador mostram as duas condições junto com o número.

**Rotação e máscara:** declaradas pelo operador (`--rotation`, `--masking`), seguindo as regras do D013
(rotação só para peças que giram no plano) e do D015 (máscara para objeto sobre fundo, conferida nas
normais). O relatório registra a fração de primeiro plano de cada imagem para essa conferência.

**Registro:**
- **MLflow:** um run por cadastro no mesmo store dos experimentos (`outputs/mlflow`, fora do Git). Os
  parâmetros são as configurações e o commit; as métricas, os limiares, a garantia e as contagens;
  os artefatos, `bank.pt`, `report.json` e `config.yaml`.
- **Versões:** cada produto é um modelo registrado e cada cadastro, uma nova versão, com o alias
  `production` apontando para a última.
- **Problema técnico:** o `mlflow.register_model` do MLflow 3 só aceita um modelo logado (com
  `MLmodel`), e um diretório de artefatos é recusado. A versão é criada com
  `MlflowClient.create_model_version` sobre o URI dos artefatos do run. O serving carrega
  `models:/<produto>@production`.
- **Rastreabilidade:** o relatório guarda o SHA-256 de cada imagem, para saber que imagens formaram
  cada versão sem guardar as imagens.

**Verificação:**
- 12 testes rápidos (101 no total) e 6 lentos.
- Injeção de bugs (D008): 14, todos detectados. Exemplos: imagem no próprio banco, rotações faltando,
  scores trocados entre imagens, alias na versão errada, imagem desfocada mantida no banco, sorteio
  reordenado.
- Cadastro real pela linha de comando: `screw` com N = 10 e seed 0 registrado como versão 1, limiares
  0,1469 e 0,1947, garantia de 9,1%.

**Limitações:**
- O limiar alto é heurístico.
- A margem do critério de duplicata é estreita.
- O desfoque é relativo ao lote.
- Rotação e máscara dependem da declaração do operador.

**Revisão externa (Astra, 20/11/2026), antes do commit.** A calibração e o notebook 09 foram
conferidos. Três pontos aceitos e corrigidos:
- **A ordem das fotos podia eliminar uma imagem boa.**
  - Problema: a primeira versão checava duplicatas antes do desfoque, na ordem dos arquivos. Uma cópia
    desfocada de uma foto nítida fica quase igual a ela na miniatura (0,12 nível no teste). Se a cópia
    vinha primeiro, a nítida era recusada como duplicata dela, e depois a cópia caía por desfoque. As
    duas se perdiam, e com poucas imagens isso pode até inviabilizar o cadastro.
  - Correção: desfoque antes, duplicatas da mais nítida para a menos nítida.
  - Teste novo nas duas ordens, que falhava na versão antiga.
  - Consequência da regra: entre duas quase duplicatas fica a de maior variância do Laplaciano. Ruído
    também aumenta essa variância, então uma cópia com ruído pode ficar no lugar da original. Para o banco
    tanto faz, porque as duas são quase iguais.
- **A garantia aparecia sem a sua condição.**
  - Problema: os 9,1% mostrados para N = 10 são um limite médio entre cadastros e só valem se as peças
    boas futuras forem permutáveis com as imagens aceitas. O próprio cadastro pode quebrar isso: ele
    filtra fotos desfocadas, e a linha continua recebendo essas fotos.
  - Correção: o relatório e a mensagem ao operador trazem a condição.
  - Fica para o Estágio 5: aplicar às imagens da linha a mesma checagem de nitidez, relativa às do
    cadastro (gravadas no relatório), e mandar as reprovadas para revisão.
- **"Os defeitos não detectados não mudam"** valia só para os defeitos com OK automático. Texto
  corrigido aqui e no notebook 09; as tabelas não mudam.

**Monografia:**
- Arquitetura: pipeline de cadastro e registro versionado.
- Metodologia: critérios de validação fixados só em normais.
- Resultados: tabela OK/revisão/defeito por N.
- Discussão: garantia média contra FAR de um cadastro, e custo da revisão humana.

## D019 — Revisão externa do encerramento do Estágio 4 (20/11/2026)

**Contexto:** o Astra revisou o encerramento do Estágio 4 (cadastros limpos, `docs/resultados.md`) e
reexecutou os testes, o notebook 09 e a conferência do MLflow. Os três produtos com alias `production`
(`bottle` v1, `screw` v2, `vial` v1), os seus limiares e os hashes das 30 imagens conferem. Três pontos
aceitos:

**1. O corte de nitidez aplicado não ficava gravado.** O Estágio 5 vai aplicar às imagens da linha o
mesmo corte do cadastro (D018). A mediana da nitidez é calculada antes de as quase duplicatas saírem, e
o relatório só guardava a nitidez das aceitas, então o corte não podia ser reconstruído. O Astra
reproduziu a diferença com fotos de `screw`: corte aplicado de 11,10 contra 11,61 reconstruído pelas
aceitas.
- **Correção:** `validate_images` devolve a mediana e o corte aplicados, e o relatório os grava em
  `validation`, com `blur_ratio` e `duplicate_difference`.
- **Teste:** um exemplo em que as duas medianas diferem (duas cópias da imagem mais nítida). Injeção de
  bugs: corte igual à mediana e mediana tirada das aceitas, os dois detectados.
- **Cadastros já registrados:** foram feitos sem o campo. Como nenhum teve imagem recusada, a mediana das
  aceitas é a mesma que foi aplicada, e o corte pode ser reconstruído. Ainda assim, convém registrar
  versões novas depois do commit, para o serviço ler sempre o mesmo campo.

**2. Duas frases do `docs/resultados.md` estavam imprecisas.**
- **Garantia:** "a menor garantia possível com N imagens" ganhou a restrição do D017: entre os
  limiares escolhidos dentre os N scores, com as peças futuras permutáveis com as do cadastro.
- **Defeitos e revisão:** o texto dizia que a faixa de revisão mandava "parte desses defeitos" (os
  perdidos) para um humano. São grupos distintos. Os defeitos com OK automático não chegam à revisão;
  a faixa atua só acima do limiar baixo (`screw`, N = 10: 24,2% OK automático, 39,2% em revisão, 36,7%
  rejeitados direto).

**3. A proporção dos conjuntos privados do `vial` foi conferida.** O Astra conferiu na fonte: 276 imagens
em cada conjunto, 78 normais e 198 defeituosas. A contagem está na Tabela 4 do preprint e na Tabela 3 da
versão publicada. O D016 cita "Tabela IV": na monografia, citar pela versão publicada (Tabela 3). A
pendência sai do `docs/resultados.md`.

**Monografia:** Arquitetura (validação repetida na linha com o corte do cadastro); Resultados (frases
corrigidas); referência à versão publicada do MVTec AD 2.

## D020 — Serviço de inferência enxuto (Estágio 5, parte 1) (20/11/2026)

**Problema:** a arquitetura do CLAUDE.md previa API em container, fila, workers horizontais e FAISS. O
Estágio 5 é o mais apertado (prazo 28/11), e a pergunta de pesquisa não depende de escala.

**Opções e decisões, com o Gabriel em 20/11:**
- **Framework:** FastAPI. Valida as requisições e gera a documentação OpenAPI. Flask e
  BentoML/LitServe foram descartados: o primeiro não tem essas duas coisas, e o segundo traz mais
  dependências e mais coisa a explicar.
- **Sem container, sem fila (Redis), sem workers.** Escalar mudaria muita coisa no sistema, e para o
  TCC seria só overhead. No Mac, o container ainda perderia a GPU (MPS), e a latência medida nele não
  seria comparável. Um processo só, dono da GPU, atende uma imagem por vez.
- **kNN exato em PyTorch, sem FAISS.** Revisa a nota do D003 de que o FAISS voltaria a ser avaliado no
  serving. O FAISS exato (`IndexFlatIP`) faz a mesma conta, só mudaria a velocidade, e no macOS ainda
  esbarra no conflito de OpenMP. O FAISS aproximado mudaria os scores, e os limiares calibrados no
  cadastro deixariam de valer.

**Desenho (`src/tcc/serving.py`, `configs/serving.yaml`):**
- **Rotas:** `POST /products/{produto}/inspect` (imagem; `heatmap=true` opcional),
  `GET /products/{produto}` (versão, limiares, garantia, avisos) e `GET /health`.
- **Versão:** a cada requisição, o serviço consulta qual versão tem o alias `production`. Um cadastro
  novo vale a partir da próxima requisição, sem reiniciar o serviço. O custo dessa consulta entra no
  teste de carga.
- **Memória:** no máximo `max_loaded` = 2 produtos carregados (270 MB por banco em `bottle` e `screw`,
  46 MB em `vial`). Sai o usado há mais tempo, e a vaga é aberta antes de carregar o novo, para a
  memória nunca passar do limite.
- **Checagens na linha, antes de rodar o modelo:**
  - lado menor abaixo da resolução;
  - grade de patches diferente da do cadastro, calculada pelas dimensões (o relatório não grava o
    tamanho da imagem, mas a grade é o que o banco exige);
  - nitidez abaixo do corte gravado no cadastro (D019).

  Uma imagem que falha volta como `invalid`, com o motivo e sem score: é preciso refazer a captura.
- **Score:** o mesmo dos experimentos (vizinho mais próximo no banco, fundo zerado quando o produto usa
  máscara, média do 1% maior). A decisão segue os dois limiares do D018.
- **Mapa de calor:** PNG em base64 com as distâncias por patch sobre a imagem. Cores mais quentes
  indicam distâncias maiores, e a escala satura no limiar alto, para a mesma cor significar o mesmo em
  todas as imagens do produto. A cor não marca exatamente quais patches passam do limiar: a paleta
  JET já fica vermelha a 90% dele (revisão abaixo). A grade é posta sobre a região que o modelo vê
  (imagem redimensionada e cortada em patches inteiros).
- **Erros:** produto ou alias inexistente dá 404, e arquivo vazio ou que não é imagem dá 400. Um produto
  cadastrado com outro backbone, ou sem o corte de nitidez (antes do D019), dá 409.

**Verificação:**
- **Testes rápidos (13, backbone falso):**
  - faixas de decisão nos limites;
  - score igual a um cálculo independente em NumPy;
  - imagem cadastrada é OK, e um patch pintado de vermelho é defeito, com o mapa vermelho no lugar
    certo;
  - mapa em imagem não quadrada com corte;
  - os três motivos de `invalid`;
  - erros;
  - versão nova servida na requisição seguinte;
  - qual produto sai da memória.
- **Teste lento:** o serviço dá às imagens de teste (boas e defeituosas, 6 por categoria) o mesmo
  score do sorteio de seed 0, N = 5, nas tabelas dos experimentos de `bottle`, `screw` e `vial`, com
  diferença relativa abaixo de 1e-5.
- **Injeção de bugs (D008):** 13 de 13 mutantes detectados. Entre eles: limites das faixas, máscara
  removida, sem troca de versão, ordem da memória, checagens desligadas, mapa com linhas e colunas
  trocadas e score pela média.
- **O corte de nitidez não barra nenhuma imagem de teste:** de 383 imagens, nenhuma ficou abaixo do
  corte (o teste inteiro de `bottle`, 83, e de `screw`, 160, e o teste público do `vial` nas 7 luzes,
  140). A menor folga é num defeito de `bottle` (17,2 contra o corte de 16,3). No `vial`, a
  superexposição chega a 42,8 contra 38,2. A subexposição tem nitidez maior (cerca de 119), por causa
  do ruído. A checagem de nitidez não detecta mudança de luz: isso fica com o monitoramento (parte 3).
- **Uso real:** o serviço, com os produtos registrados, deu as decisões esperadas. Exemplos: `bottle`
  `broken_large/000` foi defeito, e `vial` `good/000_shift_1` foi para revisão. As primeiras medidas,
  ainda sem teste de carga, ficaram entre 160 e 400 ms por imagem no MPS, alternando os três produtos
  com dois na memória. O mapa de calor acrescenta cerca de 50 a 100 ms.

**Revisão externa (Astra):** o Astra confirmou de forma independente os scores, as três faixas, a troca
de versão, os 131 testes (com os lentos), as duas decisões pela API e a nitidez das 383 fotos. A
revisão rodou em CPU; a latência no MPS e a injeção de bugs ficaram fora. Ele apontou três problemas e
uma descrição imprecisa, todos aceitos:
1. **As checagens de grade e nitidez vinham depois do DINOv2.** Uma foto desfocada ou de proporção
   errada ocupava o modelo antes de receber `invalid`, e uma imagem muito alongada podia esgotar a
   memória antes da recusa.
   - **Correção:** a grade passou a ser calculada só pelas dimensões (`features.patch_grid`), com a
     regra do torchvision: o lado menor vai à resolução, o outro é escalado e truncado, e sobram só
     patches inteiros. A ordem ficou resolução, grade, nitidez e só então o modelo.
   - **Testes:** `patch_grid` igual à grade do `prepare` em 8 tamanhos. Um deles, 700 × 729, separa
     truncar (49 patches) de arredondar (50) e confirmou que o torchvision trunca. Um backbone que
     conta as chamadas mostra que nenhuma imagem inválida roda o modelo, incluindo uma de 56 × 2000.
2. **Um arquivo vazio dava HTTP 500**, porque o OpenCV lança erro com zero bytes em vez de devolver
   `None`. Agora dá 400, como um arquivo ilegível, e o teste cobre os dois casos.
3. **Voltar o alias para um cadastro antigo quebrava a inspeção.** `bottle` v1, `screw` v1 e v2 e
   `vial` v1 não têm `validation.blur_cutoff`. O serviço carregava o banco e falhava com `KeyError` no
   meio da inspeção. Agora a versão é validada ao carregar e devolve 409 com a orientação de
   recadastrar o produto. O teste volta o alias para uma versão sem o campo. As versões em produção
   hoje têm o campo.
4. **Mapa de calor:** eu tinha dito que vermelho queria dizer "acima do limiar alto". A descrição fiel
   é a do desenho acima. Se o operador precisar saber exatamente quais regiões passam do limiar, é
   preciso uma marcação explícita (por exemplo, um contorno), que fica como melhoria possível.

Depois das correções: 16 testes rápidos do serviço e 8 da grade, 129 rápidos ao todo, e os 3 lentos
passam. A injeção de bugs pegou 18 de 18 mutantes. Os novos são: modelo rodando antes das checagens,
sem a checagem de arquivo vazio, sem a validação do corte, grade arredondada em vez de truncada e
orientação da grade trocada. O mutante do arredondamento sobreviveu na primeira rodada e motivou o
tamanho 700 × 729.

**Consequência:** o serviço atende uma imagem por vez num único processo. O throughput fica limitado
pela GPU de uma máquina, e esse limite será medido na parte 2.

**Para escalar (para a monografia, como trabalho futuro):**
- imagem de container e orquestrador;
- fila entre a câmera e os workers, com um worker por GPU;
- requisições agrupadas em lotes na GPU;
- registro do MLflow como serviço, com os artefatos num armazenamento de objetos, no lugar de sqlite
  e pasta local;
- banco em FAISS exato, ou dividido entre GPUs, se a busca dominar o tempo;
- produtos distribuídos entre workers.

**Monografia:** Arquitetura e Implementação (serviço); Discussão (o que muda para escalar; por que não
FAISS aproximado).

## D021 — Teste de carga do serviço (Estágio 5, parte 2) (20/11/2026)

**Problema:** medir o que o serviço do D020 aguenta numa máquina: latência p50/p95/p99, throughput,
memória por produto e o custo das escolhas do D020 (consultar o registro a cada requisição, carregar os
produtos sob demanda e atender uma imagem por vez).

**Desenho (`src/tcc/loadtest.py`, `configs/loadtest.yaml`):**
- **Serviço em processo próprio,** para medir a memória dele.
- **Imagens:** 20 de teste por produto, boas e defeituosas, sorteadas com seed 0. No `vial`, só a luz
  `regular`.
- **Cenários:**
  - partida a frio: a primeira requisição de cada produto;
  - sequencial: um cliente, 100 requisições por produto sem mapa de calor e 30 com;
  - simultâneo: 1, 2, 4 e 8 clientes, 64 requisições cada, no `screw`, o caminho mais longo, com
    rotação e máscara;
  - troca de produto: os três em rodízio com dois na memória, então toda requisição carrega um banco.
- **Medidas:**
  - a latência é medida pelo cliente, com upload e HTTP;
  - cada resposta traz o tempo de cada etapa dentro do serviço (`Timer`: decodificar, esperar o
    cadeado, buscar o produto, checagens, DINOv2, busca, máscara, mapa);
  - a memória do processo vem do `ps` e a da GPU do `/health`, porque a memória do MPS só é visível de
    dentro do processo;
  - por fim, com o serviço parado, o tempo de 200 consultas ao registro.
- **Teste e injeção de bugs:** um teste do resumo (percentis, throughput sobre o tempo total) e um do
  `Timer`. A injeção de bugs pegou 5 de 5 mutantes. O do `Timer` que não reinicia a contagem sobreviveu
  à primeira rodada e motivou o teste com relógio controlado.

**Problema encontrado e corrigido: blocos grandes demais na busca.** Na primeira rodada, o pool de
memória do MPS subiu de 1,1 para 2,8 GB na primeira inspeção. A causa é a busca em blocos de 65.536
linhas do banco, o padrão dos experimentos: uma consulta de 48 × 48 patches gera uma matriz de
similaridade de 600 MB por bloco. Medido no `bottle` em produção, uma imagem, com o pool esvaziado
antes de cada tamanho (`chunks.csv` da rodada definitiva):

| Tamanho do bloco | Pool do MPS depois da busca | Tempo da busca (mediana de 10) | Maior diferença nas distâncias |
|---|---|---|---|
| 65.536 | 2.727 MB | 80,4 ms | — |
| 16.384 | 1.127 MB | 65,8 ms | 0 |
| 4.096 | 1.127 MB | 66,2 ms | 0 |

O serviço passou a usar blocos de 16.384 (`SEARCH_CHUNK`). Os scores não mudam, porque o máximo por
bloco é exato: a diferença foi 0, e os testes lentos contra as tabelas continuam passando. Os
experimentos ficam como estavam. Foram descartadas três rodadas anteriores:
- uma ainda com os blocos grandes;
- uma que quebrou ao gravar os metadados (tipos do NumPy e do torch que o YAML recusa);
- a `20261120-190258`, anterior às correções da revisão abaixo e ao commit. Ela difere da definitiva
  em poucos ms.

**Resultados** (`outputs/loadtest/20261120-192836`, rodada definitiva; commit `96b71db`, sem alterações
locais; Apple M4 Pro, 48 GB, MPS, torch 2.14.1; `bottle` v2, `screw` v3 e `vial` v2 em todas as
requisições):

| Cenário | Produto | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|---|
| sequencial | `bottle` | 131,5 ms | 139,8 ms | 140,2 ms | 7,5/s |
| sequencial + mapa | `bottle` | 146,7 ms | 148,4 ms | 149,3 ms | 6,8/s |
| sequencial | `screw` | 132,6 ms | 133,2 ms | 133,8 ms | 7,5/s |
| sequencial + mapa | `screw` | 152,6 ms | 153,4 ms | 157,5 ms | 6,5/s |
| sequencial | `vial` | 118,7 ms | 120,5 ms | 120,7 ms | 8,4/s |
| sequencial + mapa | `vial` | 170,6 ms | 174,8 ms | 178,8 ms | 5,8/s |
| 1 cliente | `screw` | 132,7 ms | 133,8 ms | 134,7 ms | 7,5/s |
| 2 clientes | `screw` | 251,0 ms | 251,9 ms | 255,0 ms | 8,0/s |
| 4 clientes | `screw` | 502,7 ms | 503,6 ms | 507,8 ms | 8,0/s |
| 8 clientes | `screw` | 1.008,2 ms | 1.012,9 ms | 1.014,4 ms | 7,9/s |
| troca a cada requisição | os três | 210,8 ms | 217,5 ms | 218,7 ms | 5,3/s |

- **Onde vai o tempo** (medianas, sequencial):

  | Produto | DINOv2 | Busca | Decodificar | Máscara | Checagens |
  |---|---|---|---|---|---|
  | `bottle` | 54 ms | 66 ms | 7,9 ms | — | 1,1 ms |
  | `screw` | 54,5 ms | 66 ms | 6,4 ms | 2,2 ms | 0,8 ms |
  | `vial` | 83 ms | 16 ms | 12,5 ms | 2,7 ms | 1,8 ms |

  O `vial` tem imagem maior (grade 65 × 48) e banco menor (sem rotação). O mapa de calor custa 14 ms
  no `bottle`, 19 ms no `screw` e 39 ms no `vial`, cuja imagem é maior. HTTP e upload somam cerca de
  1,5 a 2,4 ms.
- **Consulta ao registro:** a etapa "produto" leva 1,1 a 1,2 ms por requisição. As 200 consultas
  isoladas deram p50 de 0,61 ms e p99 de 0,86 ms. Consultar a versão `production` a cada requisição
  sai barato: não precisa de cache com intervalo.
- **Carregar um produto:** 70 a 73 ms para os bancos de 270 MB (`bottle` e `screw`) e 19 ms para o de
  46 MB (`vial`), com o registro e os artefatos no disco local. Na primeira vez, 119 ms para o `bottle`.
  As 30 requisições da troca carregaram todas um banco: a menor etapa de produto foi de 17 ms, no
  `vial`. Mesmo trocando de produto a cada requisição, a latência fica em cerca de 211 ms.
- **Clientes simultâneos:** o throughput vai de 7,5 imagens/s com um cliente a 8,0 com dois e para
  aí (7,9 com oito). A latência cresce com a espera no cadeado: 873 ms de espera mediana com 8
  clientes. Isso mostra a saturação de um processo com uma GPU nesta configuração. Uma fila organizaria a espera, mas o ganho de capacidade com mais workers
  (D020, "Para escalar") não foi medido: numa GPU só, workers dividiriam o mesmo hardware.
- **Memória:**
  - Na GPU, cada banco ocupa o seu tamanho: +272 MB para `bottle` e `screw` e +46 MB para `vial`, além
    de 84 MB do modelo. Com dois produtos, o máximo é 628 MB alocados.
  - O pool do driver do MPS ficou em 1.139 MB nas leituras depois dos cenários de uso normal. Depois
    das 30 trocas, chegou a 2.163 MB: o alocador guarda a memória dos bancos que saíram. São leituras
    entre cenários, não o pico durante a inferência, que não foi medido. `torch.mps.empty_cache()` depois de tirar um
    produto devolveria essa memória; não foi feito, porque o uso normal não troca de produto a cada
    imagem.
  - A memória residente do processo (`ps`) varia entre 0,85 e 1,57 GB sem acompanhar os bancos. Na
    memória unificada do Apple Silicon ela não separa CPU e GPU, então as medidas confiáveis são as do
    MPS.
- **Decisões nas 679 requisições:** 231 OK, 215 revisão, 233 defeito, nenhuma inválida.

**Revisão externa (Astra):** o Astra recalculou os percentis das 679 requisições nos 14 grupos e
conferiu que o throughput usa o tempo total de cada cenário. Também rodou os 144 testes, com os lentos
depois da mudança dos blocos. Os pontos aceitos foram estes:
1. **A troca não recarregava em todas as requisições.** O cenário começava com `vial` e `screw` na
   memória; o primeiro `bottle` tirava o `vial`, e o `screw` seguinte já estava carregado (2,15 ms na
   etapa de produto). Foram 29 recargas em 30. A conclusão se sustenta: sem essa requisição, o p50 vai
   de 209,42 para 209,45 ms.
   - **Correção:** uma volta do rodízio sem cronômetro antes do cenário. Assim os dois produtos na
     memória são sempre os dois últimos enviados, e cada requisição cronometrada carrega o seu banco.
2. **O servidor medido podia não ser o processo do script.** Qualquer resposta 200 no `/health`
   liberava o teste, então um serviço já aberto na porta receberia as requisições enquanto o `ps` lia
   o processo novo.
   - **Correção:** o `/health` devolve o PID, e o script confere que é o processo que ele iniciou.
3. **Faltavam a versão e a duração.** O script descartava a versão devolvida pela API, e o alias
   `production` pode mudar entre rodadas.
   - **Correção:** `requests.csv` grava a versão de cada requisição, e `summary.csv` grava o tempo
     total de cada cenário (`wall_s`).
4. **Faltavam ressalvas no texto.** O pool do MPS são leituras entre cenários, não o pico, e o teste
   simultâneo mostra saturação, não o ganho de mais workers. As duas frases acima foram corrigidas.
5. **A comparação dos blocos não tinha dados brutos na pasta da rodada.** Agora o teste de carga a
   refaz no fim (`chunks.csv`): o `bottle` em produção, uma imagem, cada tamanho de bloco com o pool
   esvaziado antes. Ele grava também a maior diferença das distâncias em relação ao primeiro tamanho;
   foi 0 na rodada de conferência.

Depois das correções, a rodada definitiva foi refeita a partir do commit (`20261120-192836`). Os números
acima são dela.

**Consequência:** numa máquina, o serviço inspeciona de 6 a 8 imagens por segundo, com p99 abaixo de
180 ms por imagem com um cliente. A busca é a etapa mais cara nos produtos com rotação, e o DINOv2 nos
outros. Uma linha mais rápida que isso precisaria das ações de escala do D020, cujo ganho teria de ser
medido. Os números valem para esta máquina; o hardware vai citado com eles.

**Monografia:** Resultados (desempenho do serviço); Discussão (limite de um processo, custo da
rotação na busca, memória do MPS).

## D022 — Monitoramento sem rótulos e validação com mudança de luz (Estágio 5, parte 3) (20/11/2026)

**Problema:** o limiar do cadastro não sobrevive a uma luz nova (D016: `shift_1` e `shift_4` levam a FAR a
23–31%, e mais imagens da luz do treino não resolvem). A linha precisa perceber a mudança sem rótulos,
para recadastrar. Mas a taxa de alarmes sozinha é um sinal fraco: nos fluxos sem rótulo do `vial`, ela
muda só 2 a 6 pontos entre a luz do treino e as luzes misturadas, porque os defeitos dominam (D016).

**Decisões, com o Gabriel em 20/11:**
- **Referência: as N imagens do cadastro da versão.** São normais por construção, e o banco já guarda
  as features delas, então o monitor não precisa de dado extra (coerente com o few-shot). Foi
  descartada a janela de referência das primeiras imagens da produção (como no Evidently e no
  NannyML): ela pode conter defeitos e não percebe uma luz errada desde o início. O risco aceito é o
  poder baixo de um teste contra 10 imagens.
- **Três sinais, comparados na validação:**
  - **score**, o mesmo da decisão;
  - **mediana das distâncias dos patches do produto ao banco**, a regra de triagem sugerida na pesquisa
    bibliográfica (ShiftSplit-AD/NFAD): uma luz nova sobe as distâncias no produto inteiro, e um
    defeito sobe só alguns patches, que vão para o top 1% do score;
  - **embedding da imagem**, a média das features normalizadas dos patches do produto.
- **Execução: um script sobre o registro de inspeções.** O serviço só grava uma linha JSON por
  inspeção, e `python -m tcc.monitoring` calcula as janelas. Um endpoint de monitoramento poria
  estado e testes a mais no serviço; painéis (Prometheus/Grafana) ficam para a monografia.

**Desenho (`src/tcc/monitoring.py`, `configs/monitoring.yaml`; registro em `serving.py`):**
- **Registro:** uma linha JSON por inspeção (`outputs/serving/inspections.jsonl`): hora, nome do
  arquivo, produto, versão, decisão, score, mediana das distâncias, nitidez, tempos por etapa e o
  embedding (384 valores). Sem mapa de calor. A gravação é feita dentro do cadeado, para as linhas
  não se misturarem, e custa menos de 1 ms. Uma imagem inválida entra sem sinais. O registro deriva das
  imagens e fica fora do Git (licença).
- **Referência da versão:** os três sinais das N imagens do cadastro, calculados como o serviço os
  calcula para uma imagem nova, mas com leave-one-out nos dois que dependem do banco (cada imagem
  contra as outras e as rotações delas). Os scores da referência são exatamente os de calibração do
  relatório (teste). Em produção, essa referência iria gravada com a versão no cadastro; aqui ela é
  recalculada do `bank.pt`, que dá o mesmo resultado sem recadastrar os produtos.
- **Janelas:** inspeções consecutivas da mesma versão, sem sobreposição; a última incompleta fica de
  fora. Por janela:
  - taxas de OK, revisão, defeito e inválida;
  - score e mediana das distâncias contra a referência, por KS de duas amostras **unilateral** (alarme
    só para valores maiores). Só distâncias maiores pioram a decisão, e os valores LOO da referência,
    com banco de N − 1 imagens, já são um pouco maiores que os de uma imagem normal nova; um teste
    bilateral poderia alarmar por essa diferença;
  - embedding contra a referência por MMD com núcleo gaussiano (largura pela mediana das distâncias)
    e teste de permutação. O p-valor conta a divisão observada entre as permutações e nunca é 0.

**Parâmetros fixados antes da rodada de validação** (`configs/monitoring.yaml`, `configs/drift.yaml`):
- janela W = 20; α = 0,01 por sinal e por janela, sem correção para três sinais; 1.000 permutações;
  seed 0. O α é o critério escolhido para alarmar, não um nível garantido no score e na mediana: o KS
  pressupõe amostras independentes, e aqui os valores LOO da referência compartilham as imagens do
  banco com que as inspeções são pontuadas (revisão do Astra, abaixo);
- referências: as versões em produção (`bottle` v2, `screw` v3, `vial` v2; N = 10, seed 0);
- cada fluxo embaralhado com a seed 0, para as janelas serem parecidas entre si; as imagens do
  cadastro saem dos fluxos pelo hash do arquivo.

**Fluxos da validação (`src/tcc/drift.py`):** o serviço roda em processo próprio, com um registro só
dele, e recebe os fluxos por HTTP.
- **Luz do cadastro, sem drift** (um alarme aqui é falso alarme do monitor):
  - `vial`: 322 normais (treino fora do banco e validação), em janelas de 20 e de 5;
  - `vial`: `test_private` (276, sem rótulo, 72% defeituosas);
  - `bottle` e `screw`: treino fora do banco (199 e 310) e teste inteiro (83 e 160).
- **Outras luzes (`vial`):**
  - `test_private_mixed` (276, sem rótulo, luzes misturadas), para comparar com o `test_private`;
  - cada luz do `test_public`: uma janela de 20 (5 normais e 15 defeituosos) e uma de 5 só com os
    normais.

**Ajuste do desenho depois de uma rodada curta (o que foi visto antes da rodada completa):** uma rodada
de 98 imagens, para conferir o código de ponta a ponta, incluiu 20 imagens do teste de `bottle` e as 20
do `vial` sob `shift_1`. A janela de `bottle` (75% de defeitos) disparou os três sinais na luz do
cadastro. Os conjuntos de teste são enriquecidos de defeitos (72% a 76%), muito acima de uma linha, e uma
janela assim difere do cadastro em qualquer luz. Decisão, com o Gabriel: manter esses fluxos como caso
de estresse (quanto cada sinal confunde defeito com luz) e acrescentar janelas de 5 só com normais,
que representam uma linha de peças boas: os 5 frascos normais de cada luz e o fluxo estável de normais
cortado também em janelas de 5 (64 janelas), para medir o falso alarme no mesmo tamanho. Com 5 contra
10, o menor p-valor do KS é 1/3003, então α = 0,01 continua alcançável. Nenhum outro parâmetro mudou.

**Verificação:**
- **Testes rápidos (9 novos):**
  - a linha do registro: campos da resposta, embedding igual ao cálculo em NumPy, sem mapa, inválida
    sem sinais;
  - sinais só nos patches do produto;
  - referência igual à calibração do relatório e à busca por força bruta, com rotação;
  - o teste unilateral só alarma para valores maiores;
  - o MMD separa vetores deslocados e repete o p-valor com a mesma seed;
  - janelas por versão, cada uma contra a sua referência, com inválidas fora dos testes;
  - fluxos sem as imagens do cadastro e embaralhados, com tamanhos de janela por fluxo e o resumo.
- **Teste lento:** a referência das três versões em produção reproduz os scores de calibração do
  relatório (diferença relativa abaixo de 1e-5), com rotação no `bottle` e no `screw` e máscara no
  `screw` e no `vial`.
- **Injeção de bugs (D008):** 20 de 20 mutantes detectados. Exemplos: sem leave-one-out, vista girada
  como imagem, teste unilateral invertido ou bilateral, p-valor que pode ser 0, sinal do MMD trocado,
  janela incompleta ou sobreposta, referência da versão errada, mediana sobre todos os patches ou
  trocada pela média, embedding sem normalizar, registro sem nome do arquivo. Um sobreviveu aos testes
  rápidos (referência sem a máscara, porque o backbone falso não usa máscara) e é detectado pelo teste
  lento no `screw`.
- **Testes da validação (2) e injeção de bugs:** os fluxos tiram as imagens do cadastro e são
  embaralhados pela seed; cada fluxo tem os seus tamanhos de janela, e o resumo conta as janelas por
  tamanho. 7 de 7 mutantes de `drift.py` detectados (imagens do cadastro mantidas, sem embaralhar, seed
  ignorada, tamanhos ignorados, "qualquer sinal" trocado por "todos", resumo sem o tamanho, linhas de
  outro fluxo).

**Resultados** (`outputs/drift/20261120-200249`; código ainda sem commit, base `6b7f298`; `bottle` v2,
`screw` v3, `vial` v2 em todas as inspeções; 4 min para 1.801 inspeções, nenhuma inválida). Parcela das
janelas com alarme em cada sinal:

| Fluxo | Luz | W | Janelas | Score | Mediana das distâncias | Embedding |
|---|---|---|---|---|---|---|
| `vial`, normais | cadastro | 20 | 16 | 0 | 0 | 2 (12,5%) |
| `vial`, normais | cadastro | 5 | 64 | 0 | 0 | 1 (1,6%) |
| `bottle`, normais | cadastro | 20 | 9 | 0 | 0 | 0 |
| `screw`, normais | cadastro | 20 | 15 | 0 | 0 | 0 |
| `bottle`, teste (76% defeitos) | cadastro | 20 | 4 | 100% | 100% | 100% |
| `screw`, teste (74% defeitos) | cadastro | 20 | 8 | 37,5% | 0 | 0 |
| `vial`, `test_private` (72% defeitos) | cadastro | 20 | 13 | 46% | 23% | 7,7% |
| `vial`, `test_private_mixed` (72% defeitos) | misturadas | 20 | 13 | 92% | 69% | 23% |

Os 5 frascos normais de cada luz, uma janela cada (p-valores; alarme com p < 0,01, em negrito):

| Luz | Score | Mediana das distâncias | Embedding | Revisão | Mediana: mudança contra as normais da luz do cadastro |
|---|---|---|---|---|---|
| `regular` | 0,52 | 0,52 | 0,19 | 0% | +6,5% |
| `overexposed` | 0,52 | 0,030 | 0,052 | 20% | +20,4% |
| `underexposed` | 0,52 | 0,030 | 0,078 | 20% | +31,7% |
| `shift_1` | **0,0003** | 0,030 | 0,016 | 100% | +31,5% |
| `shift_2` | 0,52 | 0,18 | 0,13 | 20% | +12,2% |
| `shift_3` | 0,52 | 0,34 | 0,10 | 20% | +8,5% |
| `shift_4` | **0,0020** | 0,030 | **0,0100** (10/1001) | 80% | +28,9% |

Nas janelas de 20 do `test_public` (5 normais e 15 defeituosos por luz), a luz `regular` não alarmou em
nenhum sinal, mas ficou perto do limite (p de 0,013 a 0,015). As outras seis alarmaram nos três sinais,
exceto o score sob `shift_3` (p = 0,015).

**Leitura** (o que foi verificado e o que é hipótese):
1. **Numa linha de peças boas, o score achou as duas luzes que quebram o limiar.** Com 5 frascos, o KS
   do score contra os scores LOO do cadastro alarmou sob `shift_1` e `shift_4`, as duas luzes do D016,
   com o menor p-valor possível sob `shift_1` (1/3003). Não alarmou nas outras quatro, que mantêm a FAR
   dentro do limite. A taxa de revisão mostra a mesma coisa (100% e 80%). É uma janela por luz: uma
   observação, não uma taxa de detecção.
2. **Score e mediana não deram falso alarme nas normais:** 0 de 40 janelas de 20 (16 do `vial`, 9 do
   `bottle`, 15 do `screw`) e 0 de 64 janelas de 5 (`vial`). As janelas de 20 e de 5 do `vial` usam as
   mesmas 322 imagens. Os dois testes são unilaterais contra valores LOO. No score, a média LOO fica
   acima da média das normais novas nos três produtos (0,2023 contra 0,1983 no `vial`, 0,1166 contra
   0,1149 no `screw`, 0,0900 contra 0,0876 no `bottle`), o que puxa o teste para o lado conservador; na
   mediana, só no `bottle` (item 4).
3. **O embedding deu falso alarme acima de α no cadastro do `vial`:** 2 de 16 janelas de 20. Conferido
   (scripts exploratórios, fora do repositório):
   - os embeddings do serviço e da referência são idênticos para as imagens cadastradas (diferença 0),
     então não é erro de implementação;
   - a validação não difere do treino: 0 alarmes nas janelas só de validação;
   - sorteando 40 referências de 10 entre as normais registradas, com 500 permutações (a rodada usou
     1.000), o falso alarme médio fica perto de α:
     0,5% no `vial`, 0,8% no `screw` e 1,4% no `bottle`. Entre 88% e 93% dos sorteios não têm nenhum
     alarme, e o pior chega a 6,7% a 22%.

   O nível α do teste de permutação vale **em média entre cadastros**, não para um cadastro fixo, como
   a garantia do limiar (D010, resultados seção 2). O cadastro de seed 0 do `vial` está na cauda.
4. **A mediana das distâncias sobe com a luz, mas não chega a α com 5 imagens.** Nas normais, ela sobe
   de 20% a 32% sob `overexposed`, `underexposed`, `shift_1` e `shift_4` (6,5% na luz do cadastro), e o KS
   fica em p = 0,030 nas quatro. Ela muda também nas luzes que não pioram a decisão: é um sinal de que
   a aquisição mudou, não de que o limiar quebrou. No `bottle`, o leave-one-out infla a referência
   (média 0,0150 contra 0,0133 nas normais novas, p perto de 1). No `vial` e no `screw`, isso não ocorre
   (0,0503 contra 0,0519; 0,0377 contra 0,0387).
5. **Com muitos defeitos, nenhum sinal separa defeito de luz.** O score alarma com os defeitos em
   qualquer luz (`screw` 37,5%, `bottle` 100%, `test_private` 46%). A regra de triagem se sustenta em
   parte:
   - mediana e embedding ficaram estáveis com os defeitos pequenos do `screw` (0 de 8), mas não com os
     grandes do `bottle` (4 de 4);
   - no `vial`, a mediana sobe 8% no `test_private` e 21% no `test_private_mixed` (o score, 31% e 39%),
     na direção da hipótese, mas o `test_private` já alarma em 23% das janelas.

   A composição de luzes do `test_private_mixed` não é conhecida.

**Consequência para a produção (proposta, para a Discussão; redação revista com o Astra):**
- **O alarme do score** (ou a taxa de revisão) contra os scores LOO do cadastro, numa linha com poucos
  defeitos, **abre uma investigação**. Ele achou as luzes que quebram o limiar com poucas imagens e não
  deu falso alarme. O recadastro, com imagens normais da luz nova aprovadas por um humano, só vem depois
  de confirmar que a luz mudou. Nem a investigação nem o recadastro foram testados; ficam para a
  monografia.
- **Que mediana e embedding sirvam de aviso precoce é uma hipótese.** Os dois mudam também com luzes
  que ainda não quebram o limiar, mas a rodada comparou condições de luz, sem medir com quanta
  antecedência um alarme viria. Como gatilho de ação, não servem: o falso alarme do embedding depende do
  cadastro, e a mediana precisa de janelas maiores que 5.
- **Uma janela com muitos alarmes do score é ambígua.** Pode ser luz nova ou lote ruim, e sem rótulos
  quem resolve é a revisão humana. O rótulo da revisão é o que separa os dois casos.

**Limitações:**
- Só 5 frascos normais por luz, numa janela, e uma só categoria com mudança de luz.
- Uma referência por produto na rodada principal; a variação entre cadastros só foi vista no exercício
  exploratório do embedding.
- W e α fixados e não escolhidos; três sinais sem correção de multiplicidade.
- Conjuntos de teste muito mais defeituosos que uma linha.

**Revisão externa (Astra):** o Astra reprocessou o registro com as referências das versões
registradas, reproduziu as 156 janelas e confirmou o resultado principal: entre os 5 frascos normais de
cada luz, o score alarmou só sob `shift_1` e `shift_4`. Ele rodou a suíte inteira e o script das 40
referências (mesmos 0,5%, 0,8% e 1,4%). Pontos aceitos:
1. **O embedding também detecta `shift_1` quando o teste é exato** (análise posterior à rodada; a
   tabela acima fica como saiu). Com 5 contra 10 há só 3.003 divisões, e todas podem ser contadas.
   Recalculado aqui sobre o registro da rodada: p = 29/3003 = 0,00966 sob `shift_1` (as 1.000
   permutações sorteadas deram 0,016) e 20/3003 = 0,00666 sob `shift_4`. Nas outras luzes, nenhum
   alarme. No exato, o embedding acha as mesmas duas luzes que o score.
   - **Problema operacional:** os grupos do registro compartilhavam uma só sequência aleatória.
     Acrescentar inspeções de outro produto ao registro mudava as permutações de uma janela já
     fechada do `vial`, e o Astra fez uma delas perder o alarme.
   - **Correção:** o MMD é exato quando há até `exact_splits` = 10.000 divisões (janelas de 5); nas
     maiores, cada janela sorteia as permutações com uma semente própria, da seed, do grupo (produto,
     versão, fluxo) e do número da janela.
   - **Efeito colateral, registrado:** com as sementes novas, o falso alarme do embedding nas 16 janelas
     de 20 das normais do `vial` passou de 2 para 3. Essas janelas ficam perto de α, e o resultado
     depende do sorteio das permutações; nas 64 janelas de 5 (exatas) continua 1. Os outros números da
     tabela não mudam.
2. **Máscara vazia dava OK com sinais inválidos.** Se a máscara não acha nenhum patch do produto, o
   serviço zerava todas as distâncias: score 0 (OK), mediana e embedding NaN no registro.
   - **Correção:** a imagem passa a ser `invalid` ("the background mask found no product"), sem score
     nem sinais.
   - **Também:** com todos os vetores iguais, a largura do núcleo ficava indefinida e o MMD devolvia
     1/1001, um alarme. Agora devolve p = 1.
3. **O "nível de até 3%" para qualquer sinal não é garantia.** O KS pressupõe amostras independentes,
   o que não vale aqui (parâmetros, acima). O texto passou a tratar α como critério de alarme e a dar
   os denominadores separados (item 2 da leitura). A contagem certa de inspeções é 1.801.
4. **Redação da Discussão:** o alarme do score abre uma investigação, o recadastro depende de confirmar
   a mudança de luz, e o aviso precoce é hipótese (consequência, acima).

Testes depois das correções: 143 rápidos. Novos testes cobrem o MMD exato (10 divisões, independente
do gerador), os vetores iguais, a janela que mantém o p-valor quando o registro recebe outro produto e
a máscara vazia. Injeção de bugs: 5 de 6 detectados (sem o caminho exato, exato sem a divisão
observada, sem a proteção dos vetores iguais, gerador compartilhado, máscara vazia pontuada). O que
sobrevive tira o grupo da semente; é equivalente nos p-valores, porque só faz janelas de mesmo número
em grupos diferentes usarem as mesmas permutações sobre dados diferentes.

**Rodada após a primeira revisão e notebook (20/11; os números finais estão na segunda revisão, abaixo):**
depois das correções, a rodada foi refeita a partir do commit
`2c49e00`, sem alterações locais (`outputs/drift/20261120-202916`, 1.801 inspeções, nenhuma inválida,
as mesmas versões). Ela é idêntica à reanálise posterior descrita no item 1 da revisão. Em relação à
tabela da primeira rodada, só o embedding muda:
- nos 5 frascos normais, alarma sob `shift_1` (exato, 29/3003) e `shift_4` (20/3003);
- nas normais do `vial`, 3 de 16 janelas de 20 (eram 2) e 1 de 64 de 5;
- a janela de 20 da luz do cadastro no teste público fica em p = 0,020 (era 0,013).

A conferência das 40 referências foi para o notebook `10_monitoring` (função `drift.reference_draws`,
com teste e 4 de 4 mutantes detectados; o primeiro teste deixou sobreviver o de "alarme acima de α",
porque os p-valores do espião eram simétricos, e foi corrigido). Com as 1.000 permutações da rodada e
uma semente por sorteio, ela substitui a exploratória de 500:

| Produto | Cadastro registrado | Média de 40 sorteios | p90 | Máximo | Sorteios sem alarme |
|---|---|---|---|---|---|
| `vial` | 18,8% | 1,5% | 0,7% | 40,0% | 90,0% |
| `screw` | 0% | 1,2% | 6,7% | 13,3% | 87,5% |
| `bottle` | 0% | 0,8% | 0% | 22,2% | 95,0% |

A leitura do item 3 se mantém: o falso alarme do embedding fica perto de α em média entre cadastros e
varia muito de um cadastro para outro. Figura dos p-valores por luz:
`outputs/figures/10_monitoring_lights.png`.

**Segunda revisão externa (Astra):** o Astra reprocessou as 1.801 inspeções da rodada `20261120-202916`,
reproduziu as 156 janelas, os 22 resumos e as médias das 40 referências, e rodou os 144 testes rápidos e
os 16 lentos. Pontos aceitos:
1. **A validação e o monitor do serviço davam alarmes diferentes para as mesmas imagens.** A semente
   das permutações incluía o nome do fluxo na validação (`drift.py` agrupa também por fluxo), mas não
   no monitor. Nas 16 janelas de 20 das normais do `vial`, o Astra obteve 3 alarmes na validação e 1
   no monitor.
   - **Correção:** a semente usa só a seed, o produto, a versão e o número da janela, nos dois caminhos.
     Um teste confere que agrupar também por fluxo dá os mesmos p-valores do monitor.
   - **Efeito:** só o embedding muda, em três janelas de 20 com p perto de α:
     - normais do `vial`, janela 1: de 0,0070 para 0,0110;
     - normais do `vial`, janela 5: de 0,0090 para 0,0190;
     - `vial_shift_2` (5 normais e 15 defeituosos): de 0,0040 para 0,0120.

     O falso alarme do embedding nas normais do `vial` fica em 1 de 16 (6,2%). As janelas de 5 usam o
     teste exato e não mudam.
   - **Limitação registrada:** com 1.000 permutações, o alarme dessas janelas depende da semente. Ao
     longo das três versões, o falso alarme foi 2, 3 e 1 de 16. Mais permutações reduziriam esse ruído,
     mas mudariam um parâmetro fixado antes da rodada, e por isso não foram usadas. Os 6,2% valem para
     esta semente; o retrato estável é o dos 40 sorteios, com média perto de α.
2. **A referência aceitava uma imagem do cadastro sem produto sob a máscara.** Num cadastro montado para
   isso, ela entrava com score 0 e mediana e embedding NaN: o KS da mediana devolvia NaN, e o MMD um
   alarme espúrio. Os três cadastros em produção estão íntegros.
   - **Correção:** o monitor recusa a referência, nomeando a imagem e pedindo o recadastro, antes de
     qualquer teste. O mesmo caso é `invalid` no serviço.
3. **O notebook declarava nbformat 4.5 sem os `id` das células.** Agora tem os `id` no padrão do
   notebook 09.

Testes: 145 rápidos. Injeção de bugs: os 2 mutantes novos são detectados (semente pelo grupo inteiro,
referência sem produto aceita).

**Rodada definitiva** (`outputs/drift/20261120-205411`, commit `ef860d8`, sem alterações locais; 1.801
inspeções, nenhuma inválida; `bottle` v2, `screw` v3, `vial` v2). Ela repete exatamente o recálculo
acima. Em relação à tabela da primeira rodada:
- nos 5 frascos normais, o embedding alarma sob `shift_1` (exato, 29/3003) e `shift_4` (20/3003);
- nas normais do `vial`, o embedding alarma em 1 de 16 janelas de 20 e 1 de 64 de 5;
- nas janelas de 20 do teste público, a da luz do cadastro fica em p de 0,015 a 0,023, sem alarme. As
  outras seis alarmam nos três sinais, exceto o score sob `shift_3` e o embedding sob `shift_2`
  (p = 0,012).

Score e mediana são iguais aos da primeira rodada. Os 40 sorteios (notebook 10) são os mesmos da tabela
acima, e o cadastro registrado do `vial` passa a 6,2%.

**Monografia:** Arquitetura (registro e monitor); Resultados (tabelas acima); Discussão (o score como
alarme acionável, o embedding como aviso, garantia em média entre cadastros também no monitor, defeito
contra luz sem rótulos); Limitações.

## D023 — Ambiente da monografia: template do curso e TinyTeX (05/12/2026)

**Problema:** a escrita começa e o Mac não tem LaTeX. O template do curso
(`template_mba_usfcar_abnt/`) foi adaptado de um modelo da UFSC: o `main.pdf` que vem com ele é de
2022 e ainda mostra a capa da UFSC, e o template não compila com o TeX Live atual. O Gabriel não vai
usar LaTeX depois do TCC.

**Opções:** MacTeX (cerca de 5 GB, instalado no sistema, pede administrador); TinyTeX (uma pasta no
usuário); Docker com TeX Live (isolado, mas imagem de 4 GB e compilação lenta); Tectonic (um binário,
mas costuma descasar as versões de biber e biblatex, que o template usa); Overleaf (texto fora do Git
e sem compilação local).

**Decisão, com o Gabriel em 05/12:** TinyTeX 2026.12.04 em `~/Library/TinyTeX`, extraído do pacote
de release (não pelo script de instalação, que no macOS pode criar links em `/usr/local/bin`) e fora
do PATH: o `monografia/Makefile` aponta para ele. Os pacotes do template foram instalados com o
`tlmgr` sob demanda (cerca de 410 MB no total). Para remover depois da entrega: apagar a pasta.

**Atritos resolvidos:**
- O `biber` universal tenta extrair a fatia arm64 com o `lipo` e falha neste macOS. A fatia arm64 foi
  extraída à mão (`lipo -thin arm64`) e substitui o binário; o original ficou como `biber.universal`.
  Um `tlmgr update biber` desfaz a troca.
- O memoir 3.8.5 removeu `\settocpreprocessor`, que o `main.tex` do template chama nos apêndices. A
  chamada ficou protegida por `\ifdefined`; sem ela o abnTeX2 já usa o sumário tradicional.
- O make do macOS (3.81) não procura executáveis no PATH exportado; o Makefile chama o `latexmk` pelo
  caminho completo.

**Organização:** o template original fica intacto e fora do Git, como referência. A monografia está em
`monografia/`, versionada: capítulos em `capitulos/`, `.bib` extraído do bloco verificado de
`docs/pesquisa_bibliografica.md`, arquivos de compilação em `build/` e `figuras/` fora do Git, porque
pode conter imagens do MVTec (licença). Compilar com `make` em `monografia/`.

**Pendências:** confirmar com a orientadora do MBA se ela figura como orientadora; banca e data da
defesa; a ficha catalográfica do template é a da UFSC e precisa ser conferida com o curso.

**Monografia:** não entra (infraestrutura da escrita).

## D024 — Metodologia, parte experimental (05/12/2026)

**Contexto:** primeira parte da escrita (Seções 3.1 a 3.4: dados, detector, protocolo, regras e
métricas). O cadastro, o serviço e o monitoramento (3.5 a 3.7) ficam para a parte seguinte.

**Decisões de redação:**
- **Cada número vem de uma entrada deste registro ou do `docs/resultados.md`**, e as contagens de
  imagens foram conferidas de novo nos dados (`bottle` 209/20/63, `screw` 320/41/119, `vial`
  291/41/35/105).
- **O argumento de que o LOO preserva a garantia conformal (D010) entra no texto, com equação.** É
  a parte do método que não vem pronta da literatura e a mais provável de ser perguntada.
- **A regra média + 3σ é apresentada como adaptação:** no MVTec AD 2 ela usa os valores por pixel da
  validação; aqui, os scores de imagem da calibração (pesquisa bibliográfica, Sec. 4.2.2 do paper).
- **Afirmação corrigida antes de entrar:** "as execuções rodaram a partir de código registrado" é
  falso para as tabelas e experimentos do D009, D013 e D016. O texto diz que, nesses casos, o código
  foi conferido contra um commit identificado.
- **Leitura marcada como leitura:** o giro do frasco em torno do eixo é inferido da etiqueta que muda
  de lugar (D015), não medido.

**Referências conferidas** (marcas atualizadas na pesquisa bibliográfica):
- MVTec AD, CVPR 2019: Crossref (doi:10.1109/CVPR.2019.00982, p. 9584–9592). A página da CVF
  recusou a consulta automática.
- DINOv2: página do arXiv (2304.07193). A publicação no TMLR não pôde ser confirmada (o OpenReview
  bloqueou a consulta automática), então a citação é ao preprint.
- Gretton et al. (MMD): página do JMLR (v. 13, n. 25, p. 723–773, 2012). Entra na Seção 3.7.

**Problema do template:** as listas de siglas e símbolos são `longtable` e avançam o contador de
tabelas, e a primeira tabela do texto saía como "Tabela 2" (no template original, "Tabela 3"). O
contador é zerado depois dos elementos pré-textuais.

**Uso de assistentes de IA (decisão do Gabriel em 05/12):** não entra na monografia. O Gabriel
menciona a ajuda por conta própria. O texto descreve testes e injeção de bugs, sem as revisões
externas feitas por outros assistentes.

**Reescrita enxuta (05/12, pedido do Gabriel):** monografia de MBA, meta de 30 a 35 páginas
textuais. As Seções 3.1 a 3.4 caíram de 8 para menos de 4 páginas. Saíram do texto (ficam neste
registro): diferenças de implementação (FAISS, semente do PCA, commit do DINOv2), tempos e erro
numérico da decomposição por pares, critérios detalhados de seleção e a definição formal do limiar
ideal. Portas fechadas na mesma passada: correlação definida (Pearson pixel a pixel, notebook 03),
672 px e α justificados, "permutável" trocado por "a linha se parece com o cadastro".

**Revisão externa (Astra, 05/12):** aceitos os três ajustes. O detector é descrito como "modelo
pré-treinado, sem reajustar os pesos"; o último parágrafo da 3.4 virou duas perguntas curtas; a 3.1
diz que as sete luzes usam os mesmos cinco frascos. As sugestões para a Introdução (abrir com a
decisão da fábrica, delimitar "em produção") ficaram comentadas em `introducao.tex`, e as perguntas
sugeridas abriram o `docs/perguntas_banca.md`. Ordem aceita: Resultados antes do resto.

**Monografia:** é a própria Seção 3.1 a 3.4.

## D025 — Resultados e discussão (05/12/2026)

**Contexto:** Capítulo 4 escrito antes do resto da Metodologia, como o Astra sugeriu: a história do
trabalho está no parafuso e nos frascos sob luz nova.

**Decisões de redação:**
- **Seis páginas, não onze.** Duas figuras (curva FAR × defeitos não detectados, `05`; FAR por
  luz, `08`) e cinco tabelas. Os números exatos ficam nas tabelas; dispersão, faixa de revisão e
  monitoramento vão em tabela ou texto, sem figura.
- **Ficaram de fora:** a decomposição da distância entre a regra e o limiar ideal em três parcelas
  (D017), complexa e com uma parcela de causa não investigada; o histórico das versões do cadastro; os
  detalhes do falso alarme do embedding entre 40 cadastros.
- **Discussão em quatro afirmações curtas**, cada uma apoiada num resultado do capítulo.
- **Frase corrigida antes de entrar:** "o percentil 90 fica de duas a três vezes acima da garantia".
  Pela tabela, a razão vai de 1,6 a 2,3 com N de 5 a 20.
- **Conferido nos dados:** a maior parte dos defeitos perdidos do `screw` é `manipulated_front` (52% de
  24 imagens, cerca de 12,5 dos cerca de 19 perdidos com FAR de 5% e N = 20).

**Figuras:** o Makefile copia de `outputs/figures/` para `monografia/figuras/` (fora do Git) antes
de compilar.

**Monografia:** é o próprio Capítulo 4. As perguntas que ele induz estão em `docs/perguntas_banca.md`.

## D026 — Metodologia do sistema: cadastro, serviço e monitoramento (05/12/2026)

**Contexto:** Seções 3.5 a 3.7, escritas depois dos Resultados. O capítulo inteiro ocupa 6 páginas
(14 a 19); a monografia tem hoje 12 páginas textuais escritas, contando Metodologia e Resultados.

**Decisões de redação:**
- **Cada seção diz o que o sistema faz e por quê, sem detalhes de implementação.** Ficaram no
  registro: rotas da API, códigos de erro, blocos da busca, sementes das permutações, os critérios
  numéricos de duplicata e as revisões externas.
- **A frase "numa máquina, fila e workers não aumentam a capacidade" foi trocada antes de entrar.**
  O ganho não foi medido (D021); o texto diz que esses componentes mudariam o sistema sem mudar a
  pergunta e dividiriam a mesma GPU.
- **O ajuste do desenho da validação do monitor (janelas de cinco normais acrescentadas depois de
  uma rodada curta) está no texto,** porque muda a leitura do resultado e foi feito antes da rodada
  definitiva.

**Mapa de perguntas:** cinco perguntas novas. A resposta sobre as texturas foi fechada com o
Gabriel: escopo em objetos, sem citar prazo; o mesmo vale para a escolha do `vial`.

**Monografia:** é a própria Seção 3.5 a 3.7.

**Revisão externa do Capítulo 4 (Astra, 05/12/2026).** Os quatro pontos foram conferidos e aceitos:
- **4,2% e 1,4% na mesma luz pareciam contraditórios.** O primeiro é a FAR das normais de avaliação
  na luz regular; o segundo, só dos cinco frascos do teste (D016, figura `08`). A Seção 4.5 diz agora
  de onde vem cada um.
- **Título da 4.3:** "mais imagens não melhoram a regra do máximo" contrariava a Tabela 3 (FAR do
  `screw` de 15,0% para 4,4% entre N = 2 e 20). Novo título: "Com a regra do máximo, mais fotos
  reduzem principalmente os falsos alarmes".
- **14,7% contra 24,2% (D011) muda a regra e o N ao mesmo tempo.** O texto apresenta a comparação como
  entre duas opções de cadastro, sem atribuir o ganho a uma delas.
- **"Levar o detector à linha custa pouco"** virou o que foi medido: cerca de oito imagens por
  segundo, com a ressalva da cadência da linha.
- No mapa de perguntas, a resposta "Cinco frascos bastam?" deixou de abrir com "sim".

Ordem seguinte, sugerida pelo Astra: Introdução e Conclusão antes da Fundamentação.

## D027 — Introdução e Conclusão (05/12/2026)

**Decisões de redação:**
- **A Introdução abre pela decisão da fábrica** (revisão do Astra): dez fotos de peças boas, nenhuma
  de defeito, e a pergunta de onde cortar. A AUROC aparece como o que o benchmark mede, e o limiar,
  como o que a fábrica precisa.
- **O "em produção" é delimitado na Seção 1.2:** o sistema foi implementado e medido numa máquina,
  com imagens dos benchmarks, sem linha real.
- **A pergunta de pesquisa vai em itálico no parágrafo,** não no ambiente `citacao`, que a ABNT
  reserva a citações de outros autores.
- **Contribuições sem alegação de ineditismo.** A lacuna, com as referências, fica para a
  Fundamentação, que ainda depende de conferir referências.
- **Conclusão em quatro respostas curtas**, as mesmas do `resultados.md` (seção 9), mais limitações e
  trabalhos futuros. A garantia condicional (Bates et al., 2023) entra como o trabalho futuro que ataca
  a dispersão entre cadastros.
- **Duas frases ajustadas antes de entrar:** o monitor viu "uma janela por luz", e a garantia
  condicional vale "com alta probabilidade".

**Tamanho:** Introdução com 3 páginas e Conclusão com 2. A parte textual escrita soma 17 páginas;
falta a Fundamentação (meta de cerca de 6).

**Monografia:** Capítulos 1 e 5.

**Revisão externa da Introdução (Astra, 05/12/2026).** Aceitos: o detector "dá o primeiro passo"
(a pontuação) e o limiar responde à decisão, em vez de "a detecção responde à primeira metade da
pergunta", que estava errado; "sem reajustar os pesos" e "gera um alarme"; o objetivo sobre N
deixou de prometer as três regras de 1 a 20; a contribuição de iluminação se limita a "duas de seis
luzes"; "ainda não dispõe de imagens de defeitos" na abertura. Recusado: tirar os valores de N da
pergunta de pesquisa, que é a pergunta aprovada e entregue ao curso. A pergunta "o que as duas luzes
mudaram no frasco?" entrou no mapa como arriscada: a resposta (reflexos e sombras, D015) não explica o
que separa `shift_1` e `shift_4` das outras duas luzes `shift`.

## D028 — Fundamentação teórica (05/12/2026)

**Decisões de redação:**
- **Três páginas, cinco seções.** "Poucas imagens" e "AnomalyDINO" viraram uma seção só.
- **Só referências [V].** PatchCore conferido pelo Crossref (CVPR 2022, p. 14298–14308,
  doi:10.1109/CVPR52688.2022.01392) e SPADE pelo arXiv (2005.02357); os preprints são identificados
  no texto.
- **O SPARC (arXiv:2608.18585), pendente desde a pesquisa bibliográfica, foi lido antes de escrever a
  lacuna:** corrige as features, não o limiar, e só reporta métricas sem limiar. Não ocupa a lacuna e
  entra como trabalho relacionado do lado da iluminação.
- **A lacuna é escrita como "não encontrado na pesquisa feita",** nunca como "não existe", e nomeia
  os dois preprints mais próximos.
- **Frases cortadas ou ajustadas antes de entrar:** "a primeira vez que um benchmark trata o limiar"
  (não verificado); "as conclusões não dependem do detector" (não testado; virou "as regras se
  aplicam a qualquer detector, os números dependem dele"); o achado do Failing Loudly, que estava
  simplificado; o efeito da iluminação no MVTec AD 2, agora com o número (PatchCore, −2,8 pontos de
  AU-PRO).
- **Ficaram de fora:** os métodos com CLIP, o FoundAD, o ataque adversarial e a literatura de MLOps
  (Sculley, ML Test Score), que alongariam o capítulo sem sustentar a pergunta.

**Pendência de formatação:** as entradas sem local e editora saem com "[S.l.: s.n.]", e as de
software ficam sem ano. Fica para a revisão final de formato.

**Tamanho:** a parte textual fica com cerca de 20 páginas (12 a 31), abaixo da meta de 30 a 35.

**Monografia:** Capítulo 2.

**Revisão externa da Fundamentação (Astra, 05/12/2026).** Todos os pontos aceitos:
- **"Quatro famílias" punha o leave-one-out ao lado do máximo,** como alternativa, quando o método usa
  os dois juntos. Corrigido: calibrar tem dois passos (pontuações por leave-one-out, depois uma regra),
  e as regras formam três famílias. O erro vinha da organização da pesquisa bibliográfica.
- **F1 de 8,0 e 9,9** ganhou a escala (%) e a diferença entre AU-PRO (localização, sem limiar) e F1 de
  imagem (decisão sobre a peça, depois do limiar). O número da tabela do artigo não é citado, porque
  preprint e versão publicada numeram as tabelas de forma diferente (D019).
- **Linguagem da Seção 2.2:** patches e features definidos na primeira ocorrência; "dispensa o treino"
  virou "usa um modelo pré-treinado sem reajustá-lo para cada produto"; "score" virou "pontuação".
- A pergunta "299 imagens contra dez" entrou no mapa.

## D029 — Resumo e abstract (05/12/2026)

**Decisões:** um parágrafo cada, na ordem da NBR 6028 (contexto, objetivo, método, resultados,
conclusão), voz ativa, terceira pessoa, sem citações; cerca de 290 palavras no resumo e 270 no
abstract. Os números são os mesmos do texto e do `resultados.md`: reprodução a 0,1 ponto; FAR média
abaixo de 1/(N+1); um em dez cadastros acima de 27% com cinco imagens; 7,6%, 24,2% e 0,9% no `screw`
com dez imagens; 22% a 31% sob duas luzes; cerca de oito imagens por segundo. O monitor vem com a
ressalva "numa linha simulada de peças boas". Palavras-chave mantidas; no abstract, "few-shot"
virou "few-shot learning".

**Monografia:** elementos pré-textuais.

## D030 — Referências no padrão da NBR 6023 (05/12/2026)

**Problema:** as entradas saíam com "[S.l.: s.n.]", sem evento nem editora, e a documentação de
software, sem "Disponível em" nem data de acesso.

**Decisão:** completar os dados nas entradas, sem esconder as marcas da norma (o estilo `abnt` tem as
opções `nosl`/`nosn`, que a NBR 6023 não autoriza quando o dado falta).
- **Congressos:** evento, ano, cidade do evento, editora, páginas e DOI, todos do Crossref (CVPR 2019,
  CVPR 2022, ICCV 2023, WACV 2025, CVPR 2025). O local de publicação continua "[S.l.]": o Crossref dá a
  cidade do evento, não a da editora. NeurIPS 2019 pelo BibTeX oficial da página do artigo
  (organizadores, Curran Associates, v. 32).
- **Preprints e documentação:** `@online`, com o endereço e acesso em 05/12/2026; os cinco preprints
  foram conferidos no arXiv e as duas páginas de documentação responderam nesse dia.
- **Revistas:** páginas de Bates et al. (149–178) e número do artigo do MVTec AD 2 (art. 175), do
  Crossref; o campo `eid` passou a sair como "art." (preâmbulo do `main.tex`).

**Achados:** o AnomalyDINO tem DOI do IEEE (10.1109/WACV61041.2025.00136, p. 1319–1329), que a pesquisa
não tinha; o ADShift tem páginas diferentes no IEEE (6488–6500) e na CVF (6511–6523, as do `.bib`
antigo). Como a referência cita o DOI do IEEE, ficaram as páginas do IEEE. Os prenomes dos autores do
ADShift, antes só iniciais, foram conferidos no Crossref.

**Monografia:** lista de referências.
