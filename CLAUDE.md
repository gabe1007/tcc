# CLAUDE.md — TCC: detecção de anomalias industriais com poucas imagens

## Contexto

TCC individual de **Gabriel dos Santos** no MBA em Machine Learning in Production (ITI/UFSCar, Turma E).
O código e a monografia são produzidos com o Claude, sob supervisão do Gabriel. Ele vai defender o trabalho
na banca, então **explique as decisões técnicas** (o quê, por quê, alternativas descartadas) de forma curta,
e não tome decisões grandes de escopo sem perguntar.

**Tema:** Detecção de anomalias industriais com poucas imagens em produção: cadastro de novos produtos,
calibração de limiar e monitoramento.

**Pergunta de pesquisa:** com N imagens normais de um produto novo (N = 1, 2, 5, 10, 20), como calibrar
automaticamente o limiar OK/defeito **sem nenhum exemplo de defeito**, e qual o desempenho resultante
(taxa de falso alarme e de defeitos não detectados) em condições normais e sob mudança de iluminação?

**Contribuição esperada:** a ponte entre "funciona no benchmark" e "funciona na fábrica". O método de
detecção é publicado (AnomalyDINO); a contribuição está na calibração do limiar, no pipeline de cadastro,
no serving e no monitoramento. Não inventar um detector novo.

## Prazos (pontos de controle do curso)

| Data | Marco | Entrega prevista |
|---|---|---|
| 17/10/2026 | Estágio 2 | Ambiente, análise exploratória, categorias selecionadas, método base reproduzido em uma categoria |
| 31/10/2026 | Estágio 3 | Experimentos com N imagens normais + calibração do limiar; primeiros resultados |
| 14/11/2026 | Estágio 4 | Pipeline de cadastro de produto funcionando; resultados consolidados; início da escrita |
| 28/11/2026 | Estágio 5 | Serviço de inferência, testes de carga, monitoramento com simulação de drift; texto preliminar |
| 12 ou 19/12/2026 | Pré-banca | Só apresentação de slides sobre o tema; não exige monografia |
| 16 ou 23/01/2027 | Defesa | Monografia (enviada antes aos avaliadores para leitura) + apresentação de slides |

O Estágio 5 é o mais apertado: manter serving e monitoramento enxutos.

## Estado atual

- Tema, fonte de dados e cronograma aprovados/entregues.
- Repositório Git inicializado (branch `main`). Estrutura: `data/` (fora do Git), `src/tcc/`, `configs/`,
  `notebooks/`, `tests/`, `docs/`. Ambiente com uv, Python 3.12 e versões exatas (`uv sync`).
- MVTec AD completo em `data/mvtec_ad/` (15 categorias, 4,9 GB). Contagens conferidas: 3.629 normais de
  treino, 467 normais e 1.258 defeituosas no teste.
- MVTec AD 2: só o cenário `vial` (0,77 GB) baixado, em `data/mvtec_ad_2/vial/` (D015). Os outros
  cenários ficam como extensão possível.
- Pesquisa bibliográfica em `docs/pesquisa_bibliografica.md` (papers, datasets, lacuna, BibTeX).
  Respeitar as marcações de verificação: referências marcadas como não verificadas devem ser conferidas
  antes de entrar na monografia.

## Próximos passos (Estágio 2)

1. ~~**Estruturar o repositório**~~ (feito em 17/10/2026).
2. ~~**Análise exploratória**~~ (feita em 24/10/2026): `notebooks/01_dataset_overview`, `02_defects` e
   `03_normal_variability`, cada um com um resumo no fim. Figuras em `outputs/eda/`.
3. ~~**Reproduzir o AnomalyDINO**~~ (25/10/2026): nas 15 categorias, média 96,6 / 96,8 / 97,6 / 98,1 /
   98,3 contra 96,6 / 96,9 / 97,7 / 98,2 / 98,4 do paper. `screw` e `pill` ficam um pouco abaixo (ver
   D006). Código em `src/tcc/` (`features.py`, `scoring.py`, `reproduce.py`), config em `configs/`.
4. ~~**Propor as categorias**~~ (25/10/2026): `bottle` e `screw` + um cenário do MVTec AD 2; confirmar após
   a reprodução (ver D005).

## Estágio 5 (próximo, prazo 28/11/2026)

Em partes, cada uma com testes e registro no `docs/decisoes.md`:
1. ~~**Serviço de inferência**~~ (D020, `serving.py`, `configs/serving.yaml`): FastAPI, sem container,
   fila ou workers, kNN exato em PyTorch. Carrega a versão `production` de cada produto (dois na
   memória) e devolve score, decisão (OK, revisão, defeito ou imagem inválida) e mapa de calor.
   Aplica à linha a resolução, a grade e o corte de nitidez do cadastro. Subir com
   `uv run uvicorn tcc.serving:create_app --factory`.
2. ~~**Testes de carga**~~ (D021, `loadtest.py`, `configs/loadtest.yaml`, `outputs/loadtest/20261120-192836`):
   - sequencial: p50 de 119 a 133 ms e 7,5 a 8,4 imagens/s no MPS;
   - simultâneo: o throughput satura em cerca de 8/s, porque é um processo com uma GPU;
   - custos: o registro custa 1 ms por requisição e carregar um banco, 70 ms;
   - memória: busca em blocos de 16.384 linhas, que deixa o pool do MPS em 1,1 GB em vez de 2,8 GB.
   Cada resposta traz o tempo de cada etapa.
3. ~~**Monitoramento**~~ (D022, `monitoring.py`, `drift.py`, `configs/monitoring.yaml`,
   `configs/drift.yaml`, `outputs/drift/20261120-205411`, notebook `10_monitoring`):
   - o serviço registra cada inspeção em JSONL;
   - janelas de 20 são comparadas com as N imagens do cadastro em três sinais: score (KS
     unilateral), mediana das distâncias (KS unilateral) e embedding (MMD);
   - resultado: com 5 frascos normais, score e embedding acham `shift_1` e `shift_4`; score e
     mediana sem falso alarme nas normais;
   - o embedding tem falso alarme que depende do cadastro;
   - com muitos defeitos, nenhum sinal separa defeito de luz.
4. **Escrita** (começou em 05/12/2026, slides da pré-banca prontos). Fontes: `docs/resultados.md` e
   `docs/decisoes.md`.
   - Monografia em `monografia/` (template do curso, D023). Compilar com `make` nessa pasta; o
     TinyTeX fica em `~/Library/TinyTeX`, fora do PATH, e o Gabriel o apaga depois da entrega.
   - Capítulos: Introdução, Fundamentação, Metodologia, Resultados e discussão, Conclusão.
   - O template original fica em `template_mba_usfcar_abnt/`, fora do Git.
   - `monografia/figuras/` fica fora do Git (pode conter imagens do MVTec).
   - Pendentes: orientadora (a do MBA, a confirmar), banca, data da defesa e ficha catalográfica (a do
     template é da UFSC).
   - Faltam no `.bib` referências centrais (MVTec AD 2019, PatchCore, SPADE, DINOv2): entram com
     conferência na Fundamentação.

## Estágio 4 (concluído em 20/11/2026)

1. ~~Cadastro de produto~~ (D018, `onboarding.py`, `configs/onboarding.yaml`):
   - Validação: ilegível, tamanho, resolução, duplicata e desfoque.
   - Banco e scores LOO idênticos aos dos experimentos.
   - Dois limiares: o máximo LOO e o máximo mais a amplitude.
   - Avisos de garantia e de máscara.
   - Versão no registro do MLflow, com o alias `production`.
2. ~~Faixa de revisão por N~~ (D018, notebook `09_review_band`, `results.review_bands`): a faixa tira
   dos alarmes automáticos a maior parte da FAR a partir de N ≈ 5, sem mudar o OK automático dos defeitos. Sob as
   luzes `shift_1` e `shift_4`, as peças boas vão para revisão, não para rejeição.
3. ~~Produtos registrados para o serving~~: `bottle` v2, `screw` v3 e `vial` v2 (N = 10, seed 0,
   commit `ece6ca9`, com o corte de nitidez gravado, D019), no MLflow em `outputs/mlflow`.
4. ~~Resultados consolidados~~ em `docs/resultados.md`, com a fonte de cada número dos Estágios 2 a 4.
5. Escrita adiada para depois do Estágio 5, com o Gabriel em 20/11. O sistema ainda muda, e o Estágio
   5 é o mais apertado.

## Estágio 3 (concluído em 15/11/2026)

Feito em partes, cada uma com testes, injeção de bugs (D008) e registro no `docs/decisoes.md`:
1. ~~Distâncias por par de imagens~~ (D007, `scoring.py`).
2. ~~Tabelas de distâncias de `bottle` e `screw`~~ (D009, `distances.py`, em `outputs/distances/`).
3. ~~Calibração: LOO, regras e métricas~~ (D010, `calibration.py`).
4. ~~Experimento com 500 seeds + MLflow~~ (D011, `fewshot.py`; resultados em `outputs/fewshot/20261115-164716`).
5. ~~Notebooks de resultados~~ (D012): `04_calibration_rules` e `05_far_miss_curve`; figuras em
   `outputs/figures/`.
6. ~~Ablação da rotação em `screw`~~ (D013, `06_rotation_ablation`): hipótese de que a rotação esconde
   `manipulated_front` refutada; a rotação é indispensável em peças que giram.
7. ~~Iluminação no `vial` (MVTec AD 2)~~ (D015, D016; notebooks `07_vial_overview` e
   `08_lighting_vial`): `shift_1` e `shift_4` levam a FAR a 22–31% em qualquer N; a máscara protege
   contra exposição. MVTec AD 2 em `data/mvtec_ad_2/vial/`.

## Dados

- **MVTec AD** (Bergmann et al., CVPR 2019): `train/good` só tem imagens normais; `test/` tem normais
  (`good`) e defeituosas por tipo; `ground_truth/` tem máscaras por pixel dos defeitos.
- **MVTec AD 2** (Heckler-Kram et al., IJCV 2026): 8 cenários (can, fabric, fruit_jelly, rice,
  sheet_metal, vial, wallplugs, walnuts). O teste público fotografa cada objeto sob 7 luzes (só a `regular`
  aparece no treino); só ele tem anotações públicas. Os testes privados só são avaliados no servidor oficial.
- **Licença CC BY-NC-SA 4.0** (ambos): uso acadêmico ok, comercial não.
  - Nunca versionar imagens ou artefatos derivados delas (bancos de memória, embeddings) no Git.
  - Citar os papers dos datasets na monografia.
- **Categorias (provisórias até a reprodução, ver D005):** `bottle` (objeto alinhado, fácil, controle) e
  `screw` (objeto difícil: defeitos pequenos, gira) do MVTec AD, mais um cenário do MVTec AD 2 (`vial` ou
  `fruit_jelly`) para iluminação. Sem textura, por decisão do Gabriel: declarar como limitação.

## Método base: AnomalyDINO

Damm et al., WACV 2025 (arXiv:2405.14529). Repositório oficial: `dammsi/AnomalyDINO` (Apache-2.0).
Conferir os detalhes abaixo no código oficial antes de implementar.

- **Backbone:** DINOv2 ViT-S/14 **congelado**. Nada é treinado.
- **Banco de memória:** os embeddings de todos os patches das N imagens normais de referência.
- **Score por patch:** distância de cosseno ao vizinho mais próximo no banco (kNN com k = 1, exato). Nos
  experimentos o kNN é feito em PyTorch, não em FAISS, por conflito de OpenMP no macOS (ver D003 em
  `docs/decisoes.md`). O serving também usa o kNN em PyTorch (D020).
- **Score da imagem:** média do 1% de patches com maior distância.
- **Opções:** máscara de primeiro plano via PCA (útil em objetos; falha em texturas e close-ups) e aumento
  por rotação das referências (pode mascarar defeitos de rotação).
- **Alvo de reprodução** (paper, MVTec AD, AUROC de imagem, N = 1/2/4/8/16):
  96,6 / 96,9 / 97,7 / 98,2 / 98,4.
- **Limitação conhecida:** falha em anomalias lógicas (ex.: troca de fios em `cable`).

## Protocolo experimental (regras que não podem ser quebradas)

- **Sem vazamento:** imagens com defeito servem **apenas para avaliação**. Nunca usá-las para montar o
  banco, calibrar o limiar ou escolher hiperparâmetros.
- **Leave-one-out na calibração:** as N imagens de calibração formam o próprio banco, então o score de cada
  uma deve ser calculado com ela (e suas rotações, se houver aumento) **fora** do banco. N = 1 não permite
  LOO; tratar como caso especial e documentar.
- **Muitos sorteios:** para cada N, repetir com várias amostras aleatórias das imagens normais de treino
  (dezenas de seeds) e reportar média e dispersão. Um único sorteio não vale como resultado.
- **Estimar a taxa de falso alarme (FAR)** com imagens normais **não sorteadas** do treino, além das
  normais do teste. Estimar a taxa de defeitos não detectados com as imagens defeituosas do teste.
- **Grade de N:** 1, 2, 5, 10, 20 (pergunta de pesquisa) + 4, 8, 16 (comparação com a literatura).
- **Regras de limiar a comparar** (só com imagens normais):
  - Máximo dos scores normais (LOO).
  - Média + 3σ: baseline oficial do MVTec AD 2, que falha no PatchCore.
  - Quantil / conformal. Limite teórico: o menor FAR garantido é cerca de 1/(N+1).
  - EVT, opcional.
- **Métricas:** FAR e taxa de defeitos não detectados no ponto de operação são as principais. AUROC
  serve só para comparar com a literatura. Mostrar a curva FAR × defeitos não detectados por N.
- **Reprodutibilidade:** seeds fixas, configurações em arquivo, resultados salvos com a configuração que
  os gerou. MLflow para rastrear experimentos e versionar artefatos do cadastro.

## Arquitetura de produção (Estágios 4 e 5)

- **Cadastro de produto:** imagens normais → validação (resolução, desfoque, duplicatas) → embeddings →
  banco de memória → calibração do limiar → avaliação com critério mínimo → registro versionado.
- **Decisão com dois limiares:** abaixo do limiar baixo = OK; entre os dois = revisão humana (com mapa de
  calor); acima do alto = defeito. As decisões da revisão humana viram rótulos para recalibrar.
- **Serving:** API num processo só, dono da GPU, com banco por produto carregado sob demanda. Container,
  fila, workers horizontais e FAISS ficaram fora do TCC (D020) e entram na monografia como o caminho
  para escalar. Testes de carga: throughput, latência p95/p99, memória por produto.
- **Monitoramento:** distribuição dos scores de imagens normais e taxa de alarmes por produto, drift nos
  embeddings (ex.: PCA + teste de duas amostras), métricas operacionais. Validar com a mudança de
  iluminação do MVTec AD 2.

## Ambiente

- Roda localmente no Mac do Gabriel (Apple Silicon). Selecionar device na ordem `mps` → `cpu`, com
  fallback, sem assumir CUDA.
- Fixar versões das dependências. Não baixar datasets de espelhos (Kaggle/Hugging Face): usar os oficiais.

## Convenções

- Código, nomes de arquivos e commits em inglês; documentação, relatórios e monografia em português.
- Código preciso e enxuto: nada de código desnecessário, seguir boas práticas, sem abstrações
  prematuras. Testes para as partes críticas (scores, LOO, calibração, métricas).
- **Registrar em `docs/decisoes.md`** todo problema técnico encontrado e toda decisão de engenharia
  (problema, opções, decisão, consequência, onde entra na monografia), no momento em que acontece.
  É fonte da Metodologia e da Discussão sobre atritos entre benchmark e produção.
- Monografia em LaTeX, no template do curso (abnTeX2/ABNT), quando chegar a fase de escrita.
