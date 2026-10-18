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
