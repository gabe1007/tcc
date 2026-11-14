# Detecção de anomalias industriais com poucas imagens em produção

TCC do MBA em Machine Learning in Production (ITI/UFSCar), de Gabriel dos Santos.

Com N imagens normais de um produto novo (N = 1, 2, 5, 10, 20), como calibrar automaticamente o limiar
OK/defeito sem nenhum exemplo de defeito? E qual o desempenho resultante (taxa de falso alarme e de
defeitos não detectados) em condições normais e sob mudança de iluminação? O detector é o AnomalyDINO
(Damm et al., WACV 2025). A contribuição está na calibração do limiar, no cadastro de produtos, no serving
e no monitoramento.

## Estrutura

```
data/        datasets (fora do Git)
src/tcc/     código: features, scores, calibração, métricas
configs/     configurações dos experimentos
notebooks/   análise exploratória
tests/       testes das partes críticas
docs/        pesquisa bibliográfica e, depois, a monografia
```

## Ambiente

Requer [uv](https://docs.astral.sh/uv/). As versões ficam fixadas em `uv.lock`.

```bash
uv sync                     # cria .venv com Python 3.12 e as dependências
uv run nbstripout --install  # apaga as saídas dos notebooks no commit (uma vez por clone)
uv run pytest               # testes rápidos (sem modelo)
uv run pytest -m slow       # regressão da reprodução em bottle (carrega o DINOv2, ~15 s)
```

Os notebooks vão para o Git sem saídas, porque elas podem conter imagens do dataset. As figuras ficam em
`outputs/eda/` (fora do Git); para ver as saídas, rode o notebook.

Device: `mps` (Apple Silicon) com fallback para `cpu`.

## Dados

Os datasets são baixados das páginas oficiais da MVTec (não de espelhos) e extraídos em `data/`:

| Dataset | Pasta | Download |
|---|---|---|
| MVTec AD | `data/mvtec_ad/<categoria>/` | https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads |
| MVTec AD 2 | `data/mvtec_ad_2/<cenário>/` (quando necessário) | https://www.mvtec.com/company/research/datasets/mvtec-ad-2/downloads |

Licença dos dois: **CC BY-NC-SA 4.0** (uso não comercial). Imagens e artefatos derivados delas (bancos de
memória, embeddings) não são versionados.

- Bergmann et al. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR 2019.
- Heckler-Kram et al. *The MVTec AD 2 Dataset*. IJCV, 2026.
