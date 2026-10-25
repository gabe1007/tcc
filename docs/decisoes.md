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
