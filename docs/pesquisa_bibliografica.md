# Calibrar o limiar sem defeitos continua em aberto

A pergunta de pesquisa está aberta e pode ser defendida. Já existe cada peça de que ela precisa: o AnomalyDINO (WACV 2025) com DINOv2 congelado e banco de patches, a teoria conformal e de tolerância para controlar falsos alarmes usando só imagens normais, a teoria de valores extremos (EVT) e um benchmark com mudança real de iluminação (MVTec AD 2). **Nenhum trabalho encontrado junta essas peças**: calibrar o limiar do AnomalyDINO com N ≤ 20 imagens normais, informar a taxa de falso alarme (FAR) e a de defeito perdido (em vez de AUROC) e testar sob iluminação real. Os dois trabalhos mais próximos são preprints de 2026 sem revisão por pares. Thai & Anh (arXiv, out/2026) usam DINOv2 com k ≤ 8 e só corrupções sintéticas. Deng (arXiv, ago/2026) trabalha com centenas de normais. O próprio MVTec AD 2 mostra o problema: a regra oficial de limiar só com normais (**média + 3σ**) deixa o PatchCore, parente mais próximo do AnomalyDINO, com **F1 de imagem de 8,0**, enquanto outros métodos ficam entre 70 e 78 e o AU-PRO do PatchCore é competitivo. O gargalo está no limiar, não no ranqueamento ([arXiv 2503.21622](https://arxiv.org/abs/2503.21622v1)). A matemática conformal também limita o que dá para prometer. Com N escores normais, o melhor FAR garantido sem suposições extras é **1/(N+1)**: cerca de 33% com N=2, 9% com N=10 e 4,8% com N=20. Com N=1 não há leave-one-out possível. Nos dados, a combinação que funciona num Mac Apple Silicon é: MVTec AD (por categoria) e VisA para comparar com a literatura, os cenários leves do MVTec AD 2 (Vial 0,77 GB, Fruit Jelly 1,2 GB, Sheet Metal 1,53 GB) para iluminação e Eyecandies ou fotometria sintética como plano B. Cada referência abaixo traz seu status de verificação. Um terço dos dados bibliográficos clássicos veio da memória dos pesquisadores e precisa ser conferido antes de citar.

## Como ler o status de verificação

Cada referência leva uma marca. **[V]** quer dizer verificada nesta pesquisa numa fonte primária: página do arXiv, CVF, OpenReview/ICLR, editora, repositório oficial ou documentação oficial. **[P]** quer dizer parcialmente verificada: a obra existe e parte dos dados foi conferida, mas campos como volume, páginas ou lista de autores vieram da memória. **[NV]** quer dizer não verificada nesta pesquisa: veio de conhecimento prévio ou apenas de um snippet de busca. O rótulo **(preprint)** marca trabalhos sem revisão por pares confirmada. Os códigos de capítulo são **FT** (Fundamentação teórica), **TR** (Trabalhos relacionados) e **MET/ARQ** (Metodologia/Arquitetura). Números e afirmações sem link de fonte primária foram deixados de fora.

## A linhagem fundacional vai do kNN em features profundas ao AnomalyDINO

O AnomalyDINO entra melhor na monografia como **o princípio do banco de memória do PatchCore aplicado a um backbone ViT autossupervisionado**. O artigo foi confirmado na **WACV 2025** (Damm, Laszkiewicz, Lederer, Fischer; arXiv 2405.14529). O código oficial é Apache-2.0, e o README registra as licenças de terceiros: DINOv2 Apache 2.0, MVTec AD CC BY-NC-SA 4.0 e VisA CC BY 4.0 ([GitHub](https://github.com/dammsi/AnomalyDINO); [CVF](https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html)). O método dispensa treino. Usa **DINOv2 ViT-S/14** por padrão, com resolução de 448 ou 672 px no lado menor. Cada patch de teste recebe a **distância cosseno ao patch normal mais próximo**, e o escore da imagem é a **média do 1% de patches com maior distância**. Há ainda uma máscara zero-shot por PCA, aplicada só a objetos e só quando passa num teste feito na primeira referência, e aumento por rotação das referências no modo "agnostic" ([arXiv PDF v3](https://arxiv.org/pdf/2405.14529v3)). Em relação ao PatchCore, as diferenças que importam para a dissertação são quatro: não há coreset (desnecessário com 1 a 16 imagens), a distância é cosseno, o escore agrega pelo top-1% em vez do máximo, e entram máscara e rotações. A ausência de limiar é a mais importante para esta dissertação. O AnomalyDINO informa só métricas sem limiar (AUROC, AP, PRO) e não propõe regra de decisão.

O próprio artigo lista limitações que viram ameaças à validade. O método mira defeitos sensoriais de baixo nível e falha em anomalias lógicas: o "Cable Swap" fica em **50,2% ± 4,9 de AUROC**, nível de acaso. Referências pouco informativas aumentam a variância com 1 ou 2 imagens. A rotação pode esconder defeitos que são rotações (transistor deslocado). A máscara PCA falha em closes nos quais o objeto cobre metade ou mais dos patches ([arXiv PDF v3](https://arxiv.org/pdf/2405.14529v3)). A narrativa de FT que os dados sustentam tem três passos. Métodos de memória sobre features de CNN do ImageNet caem para cerca de 83–89% de AUROC no MVTec AD com 1 a 4 imagens (PatchCore 83,4 / 86,3 / 88,8). CLIP trouxe capacidade zero-shot e few-shot, quase sempre com treino auxiliar. O AnomalyDINO mostrou que features autossupervisionadas fortes com kNN simples superam os métodos visão-linguagem no MVTec AD sem treinar nada ([arXiv PDF v3](https://arxiv.org/pdf/2405.14529v3)).

| Referência | Status | Resumo | Relevância | Onde entra |
|---|---|---|---|---|
| Damm, Laszkiewicz, Lederer, Fischer. *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2*. WACV 2025. arXiv:2405.14529 ([CVF](https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html)) | [V] (DOI IEEE não obtido) | kNN de patches DINOv2 contra poucas referências normais, sem treino | Método base | MET + FT |
| Roth, Pemula, Zepeda, Schölkopf, Brox, Gehler. *Towards Total Recall in Industrial Anomaly Detection* (PatchCore). CVPR 2022. arXiv:2106.08265 ([arXiv](https://arxiv.org/pdf/2106.08265)) | [NV] dados bibliográficos; link do arXiv encontrado | Banco de patches de WideResNet-50, coreset guloso, escore kNN | Princípio do banco de memória; baseline natural | FT + MET (baseline) |
| Cohen, Hoshen. *Sub-Image Anomaly Detection with Deep Pyramid Correspondences* (SPADE). arXiv:2005.02357, 2020 | [NV] | kNN em features pré-treinadas mais correspondência por pixel | Origem do "features congeladas + kNN" | FT (breve) |
| Defard, Setkov, Loesch, Audigier. *PaDiM*. ICPR 2021 Workshops. arXiv:2011.08785 | [NV] | Gaussiana por posição de patch, distância de Mahalanobis | Ancestral das alternativas por subespaço/covariância | FT (breve) |
| Caron et al. *Emerging Properties in Self-Supervised Vision Transformers* (DINO). ICCV 2021. arXiv:2104.14294 | [NV] | Autodestilação sem rótulos em ViT | Base conceitual do backbone | FT |
| Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR 2024. arXiv:2304.07193 | [V] como preprint do arXiv (05/12/2026); TMLR não confirmado, citar pelo arXiv | Features gerais congeladas, ViT-S/B/L/g | Backbone do método | FT + MET |
| Siméoni et al. *DINOv3*. arXiv:2508.10104, 2025 | [NV] (ID do arXiv não confirmado) (preprint) | Backbone sucessor; já usado em FoundAD e AD-DINOv3 | Trabalho futuro | FT / trabalhos futuros |
| Jeong et al. *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. CVPR 2023. arXiv:2303.14814 | [NV] (venue confirmada indiretamente pela lista de referências do UniVAD) | CLIP com ensemble de prompts; WinCLIP+ acrescenta memória few-shot | Referência zero-shot que o AnomalyDINO supera (1-shot 93,1 → 96,6) | FT (paradigma CLIP) + TR |

## Os sucessores de 2024–2026 superam o AnomalyDINO no VisA, mas nenhum testa o MVTec AD 2

A literatura recente forma três grupos, e saber quais métodos dispensam treino conta para uma dissertação de produção. O primeiro reúne métodos de visão pura sobre features congeladas, sem treino: PatchCore, AnomalyDINO, SubspaceAD, UniVAD e MuSc. O segundo reúne métodos CLIP/VLM por prompt, que em geral exigem treino auxiliar ou aprendizado de prompt: APRIL-GAN, AnomalyCLIP, PromptAD, InCTRL, AnomalyGPT e IIPAD. O terceiro são cabeças leves treinadas sobre encoders congelados: FoundAD e AD-DINOv3. O sucessor direto mais forte é o **SubspaceAD** (preprint; venue CVPR 2026 não confirmada). Ele troca o banco de memória por PCA sobre DINOv2-G e chega a **97,1 / 93,2** de AUROC de imagem 1-shot em MVTec AD / VisA, contra **96,6 / 87,4** do AnomalyDINO, e guarda menos de 1 MB por categoria ([arXiv](https://arxiv.org/html/2602.23013v3)). O **UniVAD** (CVPR 2025, sem treino) atinge 97,8 / 93,5 em 1-shot e trata anomalias lógicas, mas usa RAM, Grounded SAM, CLIP-L e DINOv2-G e leva cerca de **0,7 s/imagem** ([CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_UniVAD_A_Training-free_Unified_Model_for_Few-shot_Visual_Anomaly_Detection_CVPR_2025_paper.html)). O **FoundAD** (ICLR 2026, coautoria da MVTec Software GmbH) treina um projetor de 11,8M parâmetros. Mostra que a escolha do backbone domina: no MVTec AD 1-shot, DINOv3 ViT-B dá 96,1 e DINOv2 dá 95,2 de AUROC de imagem ([arXiv](https://arxiv.org/pdf/2510.01934)).

A pesquisa achou um dado crucial para a lacuna. **Nenhum artigo few-shot encontrado traz resultados no MVTec AD 2**. FoundAD, SubspaceAD, UniVAD e o estudo adversarial avaliam só MVTec AD e VisA (e MPDD) ([FoundAD](https://arxiv.org/pdf/2510.01934); [SubspaceAD](https://arxiv.org/html/2602.23013v3)). O placar do MVTec AD 2 e os relatórios do desafio VAND 3.0 não foram consultados, então a afirmação vale "até onde a pesquisa alcançou". Outro trabalho entra como ameaça à validade em produção: Khan & Krawczyk (preprint) atacam um detector no estilo AnomalyDINO com PGD-20 (ε=8/255). O AUROC de imagem cai para cerca de **21–34%**, e a defesa proposta recupera 76,1 no MVTec AD 4-shot ([arXiv](https://arxiv.org/html/2510.13643v2)).

| Método (1-shot) | MVTec AD img/pix AUROC | VisA img/pix AUROC | Sem treino? | Fonte |
|---|---|---|---|---|
| UniVAD | 97,8 / 96,5 | 93,5 / 98,2 | Sim | [UniVAD](https://arxiv.org/html/2412.03342v2) |
| SubspaceAD | 97,1 / 97,5 | 93,2 / 98,2 | Sim | [SubspaceAD](https://arxiv.org/html/2602.23013v3) |
| **AnomalyDINO-S (672)** | **96,6 / 96,8** | **87,4 / 97,8** | Sim | [SubspaceAD](https://arxiv.org/html/2602.23013v3) |
| FoundAD (DINOv3) | 96,1 / 96,8 | 92,6 / 99,7 | Não | [FoundAD](https://arxiv.org/pdf/2510.01934) |
| PromptAD | 94,6 / 95,9 | 86,9 / 96,7 | Não | [SubspaceAD](https://arxiv.org/html/2602.23013v3) |
| WinCLIP+ | 93,1 / 95,2 | 83,8 / 96,4 | Sim | [SubspaceAD](https://arxiv.org/html/2602.23013v3) |
| APRIL-GAN | 92,0 / – | 91,2 / – | Não | [AnomalyDINO](https://arxiv.org/pdf/2405.14529v3) |
| PatchCore | 83,4 / 92,0 | 79,9 / 95,4 | Sim | [SubspaceAD](https://arxiv.org/html/2602.23013v3) |

A tabela compara protocolos diferentes e precisa de nota de rodapé na monografia. O PatchCore 1-shot aparece como 83,4 no SubspaceAD e 84,0 no UniVAD. O PromptAD vai de 94,6 (protocolo por classe) a 86,3 no FoundAD (aparentemente multi-classe) ([FoundAD](https://arxiv.org/pdf/2510.01934)). Os números do AnomalyDINO a reproduzir no MVTec AD são **96,6 / 96,9 / 97,7 / 98,2 / 98,4** com 1/2/4/8/16 imagens (672 px). O desvio entre seeds fica em ±0,4 a ±0,8 com 1 ou 2 imagens. No VisA são 87,4 / 89,7 / 92,6 / 93,8 / 94,8 ([arXiv PDF v3](https://arxiv.org/pdf/2405.14529v3)). Há um cuidado de comparabilidade: a grade da dissertação (1, 2, 5, 10, 20) só bate com a da literatura (1, 2, 4, 8, 16) em 1 e 2.

| Referência | Status | Resumo | Relevância | Onde entra |
|---|---|---|---|---|
| Lendering, Akdag, Bondarev. *SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling*. arXiv:2602.23013 (v3, mai/2026) ([arXiv](https://arxiv.org/html/2602.23013v3)) | [V] conteúdo; venue CVPR 2026 [NV] (preprint) | PCA sobre DINOv2-G em vez de banco de memória; top-1% como no AnomalyDINO | Sucessor mais próximo; ablação "memória vs. subespaço" | TR + baseline opcional em MET |
| Gu, Zhu, Zhu, Chen, Tang, Wang. *UniVAD: A Training-free Unified Model for Few-shot Visual Anomaly Detection*. CVPR 2025. arXiv:2412.03342 ([CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_UniVAD_A_Training-free_Unified_Model_for_Few-shot_Visual_Anomaly_Detection_CVPR_2025_paper.html)) | [V] | Pipeline sem treino por componentes; cobre anomalias lógicas | Principal concorrente sem treino; pesado | TR |
| Zhai, Zhou, Deng, Heckler, Navab, Busam. *Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors* (FoundAD). ICLR 2026. arXiv:2510.01934 ([ICLR](https://iclr.cc/virtual/2026/poster/10008894)) | [V] | Projetor treinado sobre encoder congelado; DINOv3 > DINOv2 > CLIP | Mostra que o backbone domina | TR |
| Yuan, Ye, Chen, Gao. *AD-DINOv3: Enhancing DINOv3 for Zero-Shot Anomaly Detection with Anomaly-Aware Calibration*. arXiv:2509.14084 ([arXiv](https://arxiv.org/abs/2509.14084)) | [V] (preprint) | DINOv3 com texto CLIP e adaptadores; zero-shot, com treino | Tendência DINOv3 | TR |
| Khan, Krawczyk. *Adversarially Robust Few-Shot Anomaly Detection with Vision Foundation Models*. arXiv:2510.13643 (v2; v1 tinha outro título) ([arXiv](https://arxiv.org/html/2510.13643v2)) | [V] (preprint) | Ataque PGD em DINOv2 + kNN; defesas PatchShift/FeaturePurifier | Riscos em produção | TR / ameaças à validade |
| Li, Huang, Xue, Zhou. *MuSc*. ICLR 2024 | [NV]; números [V] via AnomalyDINO | Zero-shot em lote, pontua contra outras imagens de teste | Exige lote de teste, relevante para produção | TR |
| Chen, Han, Zhang. *APRIL-GAN* (relatório técnico VAND 2023). arXiv:2305.17382 | [NV] (preprint/relatório) | Adaptadores lineares em CLIP com dados auxiliares | Supera o AnomalyDINO no VisA com 1 a 4 imagens | TR |
| Zhou, Pang, Tian, He, Chen. *AnomalyCLIP*. ICLR 2024; Li et al. *PromptAD*. CVPR 2024; Zhu, Pang. *InCTRL*. CVPR 2024; Gu et al. *AnomalyGPT*. AAAI 2024; Xie et al. *GraphCore*. ICLR 2023; Fang et al. *FastRecon*. ICCV 2023; Huang et al. *RegAD*. ECCV 2022 | [NV] (AnomalyGPT AAAI e WinCLIP CVPR confirmados indiretamente) | Métodos CLIP/VLM e meta-aprendizado, quase todos com treino | Contexto do estado da arte | TR |
| IIPAD (ICLR 2025) ([ICLR proc.](https://proceedings.iclr.cc/paper_files/paper/2025/file/9f7f2f57d8eaf44b2f09020f64ff6d96-Paper-Conference.pdf)); Sea-CLIP, Guo et al., WACV 2026 ([CVF](https://openaccess.thecvf.com/content/WACV2026/papers/Guo_Sea-CLIP_Mining_Semantic-Aware_Representations_for_Few-Shot_Anomaly_Detection_with_CLIP_WACV_2026_paper.pdf)) | [P] (título e autores do IIPAD não capturados; Sea-CLIP não lido) | Prompts few-shot | Menção breve | TR |
| Mahalanobis PatchCore (arXiv:2605.27748); InCTRLv2 (arXiv:2604.04632); Res²CLIP (arXiv:2605.16171); LiZAD (arXiv:2607.01949) | [NV], não lidos (preprints) | Tendências de 2026: covariância e streaming, generalistas | "Trabalhos recentes" | TR (breve) |

Para a serving, o AnomalyDINO é barato. O ViT-S a 448 px com 1 imagem roda em cerca de **60 ms/imagem** numa NVIDIA A40, e o banco de 1 imagem fica pronto em **0,52 s**. A latência depende do backbone e da resolução, não do kNN: 224 px leva 43 ms, 672 px leva 86 ms, e a 448 px o ViT-B leva 84 ms e o ViT-G 306 ms ([arXiv PDF v3](https://arxiv.org/pdf/2405.14529v3)). O kNN usa **FAISS**, e o repositório oferece `--faiss_on_cpu` para rodar sem GPU FAISS ([GitHub](https://github.com/dammsi/AnomalyDINO)). É o caminho natural num Mac sem GPU NVIDIA, mas isso é inferência: o desempenho em Apple Silicon (CPU ou MPS) não aparece em nenhuma fonte e precisa ser medido. Uma estimativa de bolso, não tirada de fonte: a 448 px, o ViT-S/14 gera 1.024 patches × 384 dimensões em float32, cerca de 1,5 MB por imagem. Com 20 imagens e rotações, o banco fica em algumas centenas de MB, folgado para busca exata (IndexFlat) num laptop.

## O limiar, não o ranqueamento, é o gargalo dos detectores por memória

As regras de limiar que usam só dados normais formam quatro famílias. A primeira são as heurísticas sobre escores normais: máximo, média + kσ, percentil. A segunda são os quantis de estatística de ordem e conformais, que garantem o FAR sem supor distribuição desde que os dados sejam permutáveis. A terceira é a **EVT** (peaks-over-threshold/SPOT), que ajusta uma Pareto generalizada à cauda para extrapolar FARs muito baixos. A quarta é a reamostragem das poucas imagens normais (leave-one-out, cross-conformal, bootstrap-conformal). No caso do AnomalyDINO, a quarta família é **obrigatória**: uma imagem de suporte pontuada contra um banco que contém seus próprios patches dá distância quase zero, e o limiar sairia muito subestimado (inferência a partir do desenho do método, [arXiv](https://arxiv.org/pdf/2405.14529)).

### O MVTec AD 2 já exige limiar sem defeitos, e a regra oficial falha no PatchCore

O artigo do MVTec AD 2 justifica sua regra assim: "since images that contain defects are unavailable". O limiar de segmentação é **a média dos valores de anomalia por pixel das imagens de validação sem defeito mais três desvios-padrão** (Sec. 4.2.2; App. B.2). O mesmo limiar serve para classificar a imagem, usando o pixel máximo como escore ([arXiv 2503.21622](https://arxiv.org/abs/2503.21622v1)). Com essa regra, o PatchCore tem F1 de pixel de **3,7 / 3,4** (TEST_priv / TEST_priv,mix) e **F1 de imagem de 8,0 / 9,9** (256×256, Tabela 12). RD, RD++, EfficientAD, SimpleNet e DSR ficam entre 70 e 78. Já no AU-PRO₀.₀₅, que não depende de limiar, o PatchCore marca **28,8**, um dos melhores ([arXiv 2503.21622](https://arxiv.org/abs/2503.21622v1)). Leitura (inferência): o ranqueamento do PatchCore é bom e o ponto de operação é péssimo. Um F1 de imagem perto de zero, num teste em que a maioria das imagens é defeituosa, sugere um limiar alto demais, que deixa passar quase todos os defeitos. Vale conferir essa interpretação no texto do artigo. É a evidência mais direta de que a calibração é o problema justamente na família do AnomalyDINO.

O anomalib, ferramenta comum na prática, agrava a confusão. O limiar "adaptativo" padrão (`F1AdaptiveThreshold`) escolhe o valor que maximiza o F1 na curva precisão-revocação da validação, ou seja, **usa rótulos de defeito**. Sem imagens anômalas na validação, ele emite um aviso e **recorre ao maior escore normal visto** ([código do anomalib](https://raw.githubusercontent.com/open-edge-platform/anomalib/main/src/anomalib/metrics/threshold/f1_adaptive_threshold.py)). Muitos F1 publicados com anomalib vêm, portanto, de limiares "oráculo". A dissertação deve declarar explicitamente que nenhum limiar viu defeitos e pode usar o máximo dos normais como baseline implícito.

### A teoria conformal dá garantias, mas grosseiras com N ≤ 20

Bates, Candès, Lei, Romano & Sesia (*Annals of Statistics*, 2023) formalizam os p-valores conformais para detectar outliers a partir só de inliers. Limiarizar em p ≤ α dá probabilidade marginal de falso alarme ≤ α. Os autores também constroem p-valores **condicionais à calibração**, que importam quando n é pequeno, porque o FAR realizado de um conjunto de calibração específico pode se afastar bastante de α ([Project Euclid](https://projecteuclid.org/journals/annals-of-statistics/volume-51/issue-1/Testing-for-outliers-with-conformal-p-values/10.1214/22-AOS2244.full)). Derivando dessa teoria (cálculo próprio, não citado de artigo): com N escores normais permutáveis e o máximo como limiar, o FAR marginal é **1/(N+1)**, e alvos menores são inatingíveis sem suposições adicionais. Condicionado à amostra de calibração, o FAR realizado do limiar "máximo de N" segue uma Beta(1, N), e P(FAR > ε) = (1−ε)^N. Com N=20 e ε=5%, essa probabilidade é **≈ 36%**: cerca de um sorteio de calibração em três passa de 5% de falso alarme. Com N=10, sobe para ≈ 60%.

| N imagens normais | Escores LOO disponíveis | Menor FAR marginal garantido (máx.) | P(FAR realizado > 5%) com limiar = máx. | P(FAR realizado > 10%) |
|---|---|---|---|---|
| 1 | 0 (LOO impossível) | indefinido | – | – |
| 2 | 2 (banco de 1 imagem) | 33,3% | 90% | 81% |
| 5 | 5 | 16,7% | 77% | 59% |
| 10 | 10 | 9,1% | 60% | 35% |
| 20 | 20 | 4,8% | 36% | 12% |

Cálculos próprios a partir da teoria conformal padrão, que pressupõe permutabilidade. O LOO a quebra levemente, porque cada escore de calibração vem de um banco com N−1 imagens.

Dois trabalhos medem o tamanho de amostra necessário e confirmam a ordem de grandeza. Deng (preprint, ago/2026) calibra alarmes industriais com um limite superior de tolerância sem supor distribuição. Com 150 normais, uma afirmação com 95% de confiança só se sustenta para FPR ≥ **1,98%**; um alvo de 1% exige **≥ 299 normais**. O autor argumenta que o AUROC não revela o FAR no ponto de operação. Os detectores testados incluem modelos de memória de patches com DINOv2, nos datasets ISP-AD e Magnetic Tile ([arXiv 2608.15090](https://arxiv.org/abs/2608.15090)). Thai & Anh (preprint, out/2026) são **o trabalho mais próximo da dissertação**. Usam DINOv2 ViT-S/14 congelado com escore por resíduo PCA (do SubspaceAD) e top-1%, k ∈ {1, 2, 4, 8}, em MVTec AD e VisA. Comparam a calibração **leave-one-image-out (LOIO)** só no alvo, cujos níveis ficam presos à grade 1/(k+1), com uma certificação entre categorias (CRESS). Com α = 0,20, o FAR no MVTec é **0,278 com k=4** e 0,200 com k=8. Sob ruído gaussiano sobe a **0,341** (~1,7× o nominal) e sob JPEG a 0,336. A certificação entre categorias exige ≥ 14 / 29 / 59 categorias de origem para α = 0,20 / 0,10 / 0,05, e na auditoria estrita **todas as 960 configurações falham**. As mudanças testadas são **só sintéticas** (brilho/contraste é o substituto mais próximo de iluminação), e os autores deixam "mudanças reais" para trabalho futuro ([arXiv 2610.00236](https://arxiv.org/html/2610.00236)).

A correção teórica para mudança de covariáveis é o conformal ponderado de Tibshirani et al. (NeurIPS 2019, [NV]), que repondera a calibração pela razão de verossimilhança. Hennhöfer & Preisach (preprint, 2026) mostram que, com poucos dados, os pesos concentram a massa em poucos pontos e o tamanho efetivo da amostra colapsa. Os p-valores ficam conservadores demais (o "colapso de resolução") e a suavização aleatória infla a variância. Por isso "reponderar para a iluminação" não salva o regime N ≤ 20 ([arXiv 2603.23205](https://arxiv.org/abs/2603.23205)). Os mesmos autores propõem variantes leave-one-out, bootstrap e cross-conformal, que deixam todas as poucas imagens normais servirem ao mesmo tempo de modelo e de calibração ([arXiv 2402.16388](https://arxiv.org/abs/2402.16388v3), [P]). A EVT/SPOT (Siffer et al., KDD 2017, [NV]) precisa de uma cauda com centenas a milhares de pontos. No nível de imagem isso não cabe em 1 a 20 imagens. No nível de patch, cada imagem rende de centenas a milhares de escores, mas patches da mesma imagem são correlacionados e não permutáveis com o máximo do teste, então a garantia formal não se transfere (inferência). Por fim, Shen & Liu aplicam controle de risco conformal à segmentação de defeitos em aço, mas suas perdas exigem imagens defeituosas na calibração. Servem como contraste: não é um método só com normais ([arXiv 2504.17721](https://arxiv.org/abs/2504.17721)).

| Referência | Status | Resumo | Relevância | Onde entra |
|---|---|---|---|---|
| Bates, Candès, Lei, Romano, Sesia. *Testing for outliers with conformal p-values*. Ann. Statist. 51(1), 2023. doi:10.1214/22-AOS2244 ([link](https://projecteuclid.org/journals/annals-of-statistics/volume-51/issue-1/Testing-for-outliers-with-conformal-p-values/10.1214/22-AOS2244.full)) | [V] (páginas não conferidas) | P-valores conformais, validade marginal e condicional, FDR via BH | Teoria central do FAR só com normais | FT + MET |
| Heckler-Kram, Neudeck, Scheler, König, Steger. *The MVTec AD 2 Dataset*. IJCV 134(4), 2026. doi:10.1007/s11263-026-02743-0 ([Springer](https://link.springer.com/article/10.1007/s11263-026-02743-0); [arXiv](https://arxiv.org/abs/2503.21622)) | [V] (venue confirmada na página da MVTec e na Springer; a página do arXiv ainda dizia "under review") | Média + 3σ só com normais; teste com iluminação mista | Benchmark, baseline de limiar, evidência de falha do PatchCore | TR + MET |
| Thai, Anh. *How Many Categories Are Enough? Distribution-Free Certification Limits for Few-Shot Anomaly Thresholds*. arXiv:2610.00236, 2026 ([arXiv](https://arxiv.org/abs/2610.00236)) | [V] (preprint, muito recente) | LOIO com k ≤ 8 e certificação entre categorias; FAR acima do nominal sob corrupção | Trabalho mais próximo | TR + MET |
| Deng. *Distribution-free false-alarm calibration and chance-corrected spatial evaluation for industrial anomaly detection*. arXiv:2608.15090, 2026 ([arXiv](https://arxiv.org/abs/2608.15090)) | [V] (preprint) | Limite de tolerância; 299 normais para FPR de 1% com 95% | Argumento de tamanho de amostra | TR + FT |
| Hennhöfer, Preisach. *Between Resolution Collapse and Variance Inflation: Weighted Conformal Anomaly Detection in Low-Data Regimes*. arXiv:2603.23205, 2026 ([arXiv](https://arxiv.org/abs/2603.23205)) | [V] (preprint; prenomes não capturados) | Conformal ponderado colapsa com n pequeno | Por que a reponderação falha com N ≤ 20 | FT + TR |
| Hennhöfer, Preisach. *Leave-One-Out-, Bootstrap- and Cross-Conformal Anomaly Detectors*. arXiv:2402.16388 ([arXiv](https://arxiv.org/abs/2402.16388v3)) | [P] só existência; venue [NV] (preprint) | Conformal eficiente em dados escassos | Justifica a calibração LOIO | FT + MET |
| Shen, Liu. *Conformal Segmentation in Industrial Surface Defect Detection with Statistical Guarantees*. arXiv:2504.17721 ([arXiv](https://arxiv.org/abs/2504.17721)); versão em *Mathematics* 13(15):2430 ([DOI](https://doi.org/10.3390/math13152430)) | [V] arXiv; periódico [P] (só pelo DOI) | Controle de risco conformal com calibração supervisionada | Contraste: exige defeitos | TR |
| anomalib, `F1AdaptiveThreshold`/`ManualThreshold` ([código](https://raw.githubusercontent.com/open-edge-platform/anomalib/main/src/anomalib/metrics/threshold/f1_adaptive_threshold.py)) | [V] | Limiar F1-máx com rótulos; fallback para o máximo dos normais | Alerta sobre vazamento de rótulos; baseline | TR + MET |
| Angelopoulos, Bates. *A Gentle Introduction to Conformal Prediction…* arXiv:2107.07511 (FnT ML 2023) | [NV] | Tutorial; quantil ⌈(n+1)(1−α)⌉/n; cobertura Beta | Base didática | FT |
| Laxhammar, Falkman. *Inductive conformal anomaly detection…* Ann. Math. Artif. Intell. 74:67–94, 2015 | [NV] | ICAD: taxa de alarme ≤ ε | Origem do conformal em AD | FT |
| Tibshirani, Barber, Candès, Ramdas. *Conformal Prediction Under Covariate Shift*. NeurIPS 2019. arXiv:1904.06019 | [NV] | Conformal ponderado pela razão de verossimilhança | Rota teórica para iluminação | FT |
| Siffer, Fouque, Termier, Largouët. *Anomaly Detection in Streams with Extreme Value Theory* (SPOT/DSPOT). KDD 2017. doi:10.1145/3097983.3098144 | [NV] | Cauda GPD, limiar para risco-alvo; DSPOT com drift | Alternativa EVT; cauda em nível de patch | FT + TR |
| Gibbs & Candès (NeurIPS 2021); Barber et al. (Ann. Statist. 2023); Angelopoulos et al. (*Learn then Test*; *Conformal Risk Control*, ICLR 2024); Vovk (ACML 2012); Wilks (1941) | [NV] | Conformal adaptativo/sem permutabilidade; validade condicional; limites de tolerância | Recalibração online; fundamentação Beta/PAC | FT |
| *nonconform*: biblioteca Python. arXiv:2605.13642 ([arXiv](https://arxiv.org/pdf/2605.13642)) | [P] só existência (preprint) | Embrulha detectores com p-valores conformais | Ferramenta possível | MET (opcional) |

## A iluminação desloca os escores normais, e o drift pode ser detectado sem rótulos

O MVTec AD 2 dá o número que motiva o capítulo de monitoramento. Os conjuntos de treino e validação usam só a iluminação regular. **TEST_priv** usa a iluminação do treino. **TEST_priv,mix** mostra as mesmas cenas com condições vistas e não vistas sorteadas por imagem: mudança de exposição, spots, segundo ring light e back light, que geram reflexos (Vial), iluminação irregular (Wall Plugs) e mudança de temperatura de cor (Rice, Walnuts) ([arXiv PDF](https://arxiv.org/pdf/2503.21622)). Em AU-PRO₀.₀₅ médio, a queda de TEST_priv para TEST_priv,mix é pequena para os métodos de memória e reverse distillation: **PatchCore −2,8 pp, RD −1,4**. É grande para **EfficientAD (−11,6)** e **MSFlow (−12,4)**. O EfficientAD despenca em objetos específicos (Wall Plugs 20,3 → 1,2) ([arXiv PDF](https://arxiv.org/pdf/2503.21622)). O RAD (preprint) chega à mesma conclusão de forma qualitativa: "memory-bank-based methods exhibit stronger robustness against uneven illuminations" ([arXiv](https://arxiv.org/html/2406.07176v2)). As duas fontes sustentam a escolha de um kNN de memória para produção. Mas mesmo o PatchCore perde cerca de 10% relativo de AU-PRO. E, como a calibração do MVTec AD 2 é fixa, o efeito da iluminação **sobre o limiar** nunca foi medido separadamente, só sobre o ranqueamento. A pesquisa não encontrou nenhum número do AnomalyDINO no TEST_priv,mix.

Uma linha recente trata "normal que mudou" como fonte principal de falso alarme. O ADShift (Cao, Zhu, Pang, ICCV 2023) é a citação canônica para "AD sob mudança de distribuição": mostra que métodos de generalização OOD funcionam mal em AD sem anomalias rotuladas ([CVF](https://openaccess.thecvf.com/content/ICCV2023/papers/Cao_Anomaly_Detection_Under_Distribution_Shift_ICCV_2023_paper.pdf)). O AeBAD (preprint; versão em periódico [NV]) tem normais de teste deslocados "mainly caused by changes in illumination and viewpoint" ([arXiv](https://arxiv.org/abs/2304.02216)). Liao et al. (preprint) adaptam um banco de memória com distância de Sinkhorn robusta e poucos dados do alvo ([arXiv](https://arxiv.org/abs/2503.14910)). Dois preprints de agosto de 2026 chegam ao caso exato da dissertação. O **ShiftSplit-AD** decompõe a matriz de resíduos ao patch normal mais próximo, sobre **DINOv2 congelado**, em uma parte de baixo posto (mudança) e uma parte esparsa por linhas (defeito). No AeBAD-S, o AUROC sobe de 0,678 para 0,729, mas o AUROC no MVTec limpo cai de 0,989 para 0,913 ([arXiv](https://arxiv.org/abs/2608.27610)). O **NFAD** estima um "subespaço de incômodo" a partir de perturbações que preservam o conteúdo (iluminação, fundo, ponto de vista) e o suprime, sem rótulos nem dados do alvo, com 91,0% no AeBAD-S ([arXiv](https://arxiv.org/abs/2608.29112)). Um terceiro, o **SPARC** ("Subspace Position-Aware Robust Few-Shot Calibration for Distribution-Shifted Industrial Anomaly Detection", arXiv:2608.18585), parece tocar exatamente a interseção calibração few-shot + mudança, mas **só o título foi visto** ([arXiv](https://arxiv.org/pdf/2608.18585)). Ele precisa ser lido antes de reivindicar a lacuna.

Para detectar drift sem rótulos, a referência fundacional é *Failing Loudly* (Rabanser, Günnemann, Lipton, NeurIPS 2019). A melhor abordagem combina testes de duas amostras com redução de dimensionalidade por classificadores pré-treinados, e classificadores de domínio ajudam a caracterizar a mudança ([NeurIPS](https://papers.neurips.cc/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html)). Um DINOv2 + kNN não tem softmax, então o análogo do BBSD é monitorar **as próprias distribuições de saída do modelo**: o escore de imagem e as distâncias kNN por patch no fluxo normal, comparados a uma janela de referência por KS ou Wasserstein. Esse monitor complementa um monitor de embeddings (MMD ou classificador de domínio sobre features agregadas do DINOv2). Esse mapeamento é inferência; nenhum artigo encontrado o faz para AD industrial. As ferramentas trazem padrões utilizáveis como pontos de partida, descritos como padrões e não como valores validados. O Evidently tem método `model` (AUC do classificador de domínio > **0,55**), `ratio` (> **20%** dos componentes com drift) e `mmd` ([Evidently](https://docs.evidentlyai.com/metrics/customize_embedding_drift)). O NannyML reconstrói por PCA com 65% da variância e alerta a **±3σ** da referência ([NannyML](https://nannyml.readthedocs.io/en/stable/how_it_works/multivariate_drift.html)). O alibi-detect oferece KS, MMD, LSDD e CVM, com variantes online, e se descreve como "source-available" ([GitHub](https://github.com/SeldonIO/alibi-detect)). A mudança para Business Source License é [NV] e deve ser checada antes de recomendar. O ShiftSplit-AD e o NFAD sugerem uma regra de triagem que pode virar hipótese de arquitetura. Aumento difuso e global das distâncias kNN em muitas imagens indica provável drift de aquisição, que aparece também no monitor de embeddings. Patches esparsos e localizados com distância alta em imagens isoladas indicam provável defeito, que aparece na cauda do monitor de escores com embeddings estáveis. A hipótese pode ser testada com TEST_priv contra TEST_priv,mix e com as imagens anômalas.

| Referência | Status | Resumo | Relevância | Onde entra |
|---|---|---|---|---|
| Cao, Zhu, Pang. *Anomaly Detection Under Distribution Shift*. ICCV 2023, pp. 6511–6523. doi:10.1109/ICCV51070.2023.00599 ([CVF](https://openaccess.thecvf.com/content/ICCV2023/papers/Cao_Anomaly_Detection_Under_Distribution_Shift_ICCV_2023_paper.pdf)) | [V] (datasets usados [NV]) | Benchmarks e método para AD sob mudança | Citação canônica | TR |
| Cheng, Cao, Chen, Shen. *RAD: A Comprehensive Dataset for Benchmarking the Robustness of Image Anomaly Detection*. arXiv:2406.07176 ([arXiv](https://arxiv.org/html/2406.07176v2)) | [V] (preprint; venue [NV]) | Memória mais robusta a iluminação (qualitativo) | Apoia a escolha da arquitetura | TR |
| Zhang, Zhao, Zhang, Sun, Chen. *Industrial Anomaly Detection with Domain Shift…* (AeBAD/MMR). arXiv:2304.02216 ([arXiv](https://arxiv.org/abs/2304.02216)) | [P] (periódico *Adv. Eng. Informatics* [NV]) | Normais deslocados por iluminação/ponto de vista | Dataset de mudança | TR |
| Liao et al. *Robust Distribution Alignment for Industrial Anomaly Detection under Distribution Shift*. arXiv:2503.14910 ([arXiv](https://arxiv.org/abs/2503.14910)) | [V] (preprint) | Alinhamento Sinkhorn do banco de memória | Adaptação do banco | TR |
| Chen et al. *Filter or Compensate…* (FiCo). arXiv:2412.10115 ([arXiv](https://arxiv.org/abs/2412.10115)) | [V] (preprint; AAAI 2025 [NV]) | Invariância em RD sob mudança | Contexto | TR |
| Muhamath. *ShiftSplit-AD: Separating Domain Shift from Defects in Foundation-Feature Visual Anomaly Detection*. arXiv:2608.27610 ([arXiv](https://arxiv.org/abs/2608.27610)) | [V] (preprint) | Baixo posto (mudança) + esparso (defeito) em DINOv2 + kNN | Base da regra de triagem drift × defeito | TR + ARQ |
| Cao, Nghiem, Nguyen, Rekimoto, Wu. *NFAD: Nuisance-Filtered Anomaly Detection Under Distribution Shift*. arXiv:2608.29112 ([arXiv](https://arxiv.org/abs/2608.29112)) | [V] (preprint) | Subspaço de incômodo a partir de perturbações | Inspira aumento fotométrico no onboarding | TR |
| SPARC. arXiv:2608.18585 ([arXiv](https://arxiv.org/pdf/2608.18585)) | [NV], só título (preprint) | Calibração few-shot robusta a mudança | **Possível concorrente direto: ler antes de fechar a lacuna** | TR |
| Rabanser, Günnemann, Lipton. *Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift*. NeurIPS 2019. arXiv:1810.11953 ([NeurIPS](https://papers.neurips.cc/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html)) | [V] (tabelas detalhadas [NV]) | Testes de duas amostras com redução por classificador | Teoria do monitor de drift | FT + MET |
| Lipton, Wang, Smola. *Detecting and Correcting for Label Shift with Black Box Predictors* (BBSD). ICML 2018; Gretton et al. *A Kernel Two-Sample Test* (MMD). JMLR 13, 2012 | [NV] | Origem do BBSD e do MMD | Fundamentos | FT |
| Evidently, NannyML, alibi-detect (documentação oficial) | [V] | Classificador de domínio, PCA ±3σ, MMD/KS online | Implementação do monitor | ARQ |
| Costanzino et al. *Test Time Training for Industrial Anomaly Segmentation*. CVPRW 2024. arXiv:2404.03743 | [P] | TTA usando anomalias do teste | Contraste (adapta a defeitos, não a luz) | TR |
| Liu et al. *UCAD*. AAAI 2024 ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/28153)); Yang, Deng, Man. *CADIC: Continual Anomaly Detection Based on Incremental Coreset*. arXiv:2511.08634 ([arXiv](https://arxiv.org/abs/2511.08634)) | UCAD [P]; CADIC [V] (preprint) | AD contínuo; banco de coreset incremental (CADIC 0,972 no MVTec AD) | Precedente para atualizar o banco sem retreinar | TR + ARQ |
| *Unsupervised industrial anomaly detection using paired well-lit and low-light images*. J. Comput. Des. Eng. 12(5), 2025 ([OUP](https://academic.oup.com/jcde/article/12/5/41/8119431)) | [NV], só busca | Pouca luz tratada no modelo | Menção | TR (breve) |

## Em MLOps, o banco de memória é um artefato de dados versionado

A sequência de fundamentação que as notas sustentam começa em Sculley et al. (2015), que explicam por que a dívida técnica de ML existe ([NeurIPS](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html), [P]). Kreuzberger, Kühl & Hirschl (IEEE Access 2023) dão a definição e a arquitetura de MLOps ([IEEE Xplore](https://ieeexplore.ieee.org/document/10081336), [P]: volume e páginas a conferir). Paleyes, Urma & Lawrence trazem os desafios de implantação ([arXiv](https://arxiv.org/abs/2011.09926v3), [P]: venue ACM CSUR a conferir), e Shankar et al. trazem as dores práticas a partir de entrevistas ([arXiv](https://arxiv.org/abs/2209.09125), [V] como preprint). O *ML Test Score* (Breck et al., IEEE BigData 2017) serve para avaliar a prontidão ([Google Research](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/), [V]). O MLflow fecha a cadeia com a implementação concreta. O registro oferece versões que se incrementam, **aliases** mutáveis (como `champion`) que redirecionam o tráfego sem mudar código, e rastreabilidade até a execução que gerou cada versão ([MLflow](https://mlflow.org/docs/latest/ml/model-registry/), [V]). A depreciação dos "stages" em favor de aliases é [NV].

No AnomalyDINO, **o banco de memória é um artefato de dados que faz o papel de modelo**. A dívida de "dependências de dados" de Sculley vale diretamente: as N imagens normais de cada produto, seus hashes, a configuração (backbone, resolução, rotações, máscara) e o limiar calibrado precisam ser versionados juntos. Isso é inferência para o capítulo de arquitetura. O desenho que decorre dele é: um modelo registrado por produto; cada versão contém banco, configuração, limiar e as estatísticas de referência do monitor; e o alias `champion` é consumido pelos workers de inferência. A remediação de drift fica barata. Basta capturar algumas imagens normais sob a nova iluminação, acrescentá-las ao banco, recalibrar e registrar uma nova versão, como sustentam CADIC e Liao et al. O risco de governança é absorver defeitos no banco, e por isso o aceite humano das novas imagens normais é obrigatório. O estudo BowTie (Szklarzewski et al., preprint, ago/2026) dá base empírica a esse desenho. Os 19 modelos não supervisionados foram "less stable than typically reported on MVTec AD", sensíveis ao pré-processamento, e nenhum foi robusto em todas as condições. A qualidade dos dados normais de treino afeta a implantação, e os autores implantaram uma ferramenta humano-no-laço com heatmaps e regiões refinadas por SAM que o inspetor aceita ou rejeita. O estudo não traz números de latência nem de falso alarme ([arXiv](https://arxiv.org/abs/2608.07770)).

Para servir, o FAISS é a citação de motor kNN. *The Faiss Library* (Douze et al.) saiu em *IEEE Transactions on Big Data* 12(2):346–361, 2025 ([OpenAlex](https://api.openalex.org/works/doi:10.1109%2FTBDATA.2025.3618474), [V]). Com bancos few-shot, a busca exata cabe em CPU. Índices IVF/PQ só compensam quando muitos produtos dividem um processo, e então a alavanca de escala é horizontal: workers atrás de uma fila (inferência a medir). O anomalib serve de implementação de referência e inclui um modelo AnomalyDINO ([docs](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/anomaly_dino.html)). A citação acadêmica dele (Akcay et al., arXiv:2202.08341; ICIP 2022 [NV]) precisa de conferência. Não apareceu nenhuma fonte revisada por pares com números de fábrica (latência por imagem, FAR por turno, custo de rejeição falsa contra escape), e essa lacuna merece menção explícita no texto.

| Referência | Status | Resumo | Onde entra |
|---|---|---|---|
| Sculley et al. *Hidden Technical Debt in Machine Learning Systems*. NIPS 2015, pp. 2503–2511 | [P] (hash da URL e páginas [NV]) | Dívida técnica; monitoramento essencial | FT; motiva ARQ |
| Kreuzberger, Kühl, Hirschl. *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*. IEEE Access 11, 2023. doi:10.1109/ACCESS.2023.3262138 | [P] (registro no Xplore [V]; vol./págs./DOI [NV]) | Definição, princípios, componentes | FT + ARQ |
| Paleyes, Urma, Lawrence. *Challenges in Deploying Machine Learning: A Survey of Case Studies*. ACM CSUR 55(6), 2022. doi:10.1145/3533378 | [P] (arXiv [V]; ACM [NV]) | Desafios por etapa | FT + TR |
| Breck, Cai, Nielsen, Salib, Sculley. *The ML Test Score…* IEEE BigData 2017 | [V] (páginas [NV]) | Rubrica de 28 testes | MET (autoavaliação do protótipo) |
| Shankar, Garcia, Hellerstein, Parameswaran. *Operationalizing Machine Learning: An Interview Study*. arXiv:2209.09125 | [V] (preprint; CSCW [NV]) | Entrevistas com 18 MLEs; fadiga de alertas | FT + TR |
| Douze et al. *The Faiss Library*. IEEE TBD 12(2):346–361, 2025. doi:10.1109/TBDATA.2025.3618474 | [V] | Índices exatos, IVF, PQ, HNSW, GPU | ARQ |
| Johnson, Douze, Jégou. *Billion-scale Similarity Search with GPUs*. IEEE TBD 7(3), 2021 | [NV] | kNN em GPU | ARQ (opcional) |
| Szklarzewski et al. *From Benchmark Performance to Tool Deployment: Human-in-the-Loop Anomaly Detection*. arXiv:2608.07770 | [V] (preprint) | Lacuna benchmark → produção; ferramenta HITL | TR + ARQ |
| MLflow Model Registry (documentação oficial) | [V] | Versões, aliases, rastreabilidade | ARQ |

## MVTec AD e VisA servem para comparar, MVTec AD 2 para iluminação e Eyecandies como plano B

O critério de escolha cruza três eixos: haver baselines few-shot publicados, haver mudança de iluminação e o download caber num Mac. **Nenhum dataset atende aos três.** O **MVTec AD** tem 15 categorias e 5.354 imagens de 700 a 1024 px ([S] [revisão](https://arxiv.org/pdf/2305.13261)). O arquivo completo tem 4,9 GB, mas há **downloads por categoria** de 104 MB (toothbrush) a 705 MB (carpet) ([downloads MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads)). É o benchmark com números do AnomalyDINO, está quase saturado e não tem divisão controlada de iluminação. O **MVTec AD 2** tem 8 cenários e 8.004 imagens de 1400 a 4224 px de largura, num arquivo total de 30,4 GB. Cada cenário tem arquivo próprio e uma pasta `validation/good` com 19 a 48 normais ([arXiv](https://arxiv.org/html/2503.21622v1); [downloads](https://www.mvtec.com/company/research/datasets/mvtec-ad-2/downloads)). O ponto forte dele é que treino e validação usam só iluminação regular, enquanto TEST_public e TEST_private_mixed trazem iluminação alterada. A limitação: o ground truth dos testes privados não é público, e a avaliação passa pelo servidor benchmark.mvtec.com ([MVTec AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)). Não se sabe se os nomes de arquivo do TEST_public indicam a condição de luz ([NV]; conferir após o download). O **VisA** (ECCV 2022) é o complemento mais forte: 12 subconjuntos, 10.821 imagens, protocolo oficial **2cls_fewshot** e licença **CC BY 4.0**, que permite uso comercial ([spot-diff](https://github.com/amazon-science/spot-diff)). Tamanho (~1,8 GB) e resolução (~1500×1000) são [NV].

| Dataset | Tamanho / categorias | Iluminação | Licença | Download | Papel na dissertação |
|---|---|---|---|---|---|
| MVTec AD [V] | 15 cat.; ~5,4k imgs [S]; 4,9 GB (104–705 MB por cat.) | Sem divisão controlada | CC BY-NC-SA 4.0 | Formulário + links por categoria ([MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads)) | **Principal**, para comparar com a literatura |
| MVTec AD 2 [V] | 8 cenários; 8.004 imgs; 30,4 GB (0,77–10 GB por cenário) | **Real**: treino regular, teste misto | CC BY-NC-SA 4.0 | Formulário; servidor para o teste privado ([MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)) | **Principal**, para iluminação |
| VisA [V] | 12 subconj.; 10.821 imgs; ~1,8 GB [NV] | Nenhuma documentada | **CC BY 4.0** | Tarball S3 ([GitHub](https://github.com/amazon-science/spot-diff)) | **Validação extra** com baselines few-shot; alimentos |
| Eyecandies [V] | 10 doces sintéticos; tamanho [NV] | **6 iluminações por amostra** (sintético) | [NV] | [Página](https://eyecan-ai.github.io/eyecandies/) | **Plano B** para ablação controlada de luz |
| MPDD [P] | >1.000 imgs; 6 cat. [NV] | "Condições complexas" (luz/pose) [NV] | Ver LICENSE do repositório | SharePoint VUT ([GitHub](https://github.com/stepanje/MPDD)) | Validação extra opcional |
| MVTec LOCO AD [V] | 5 cat.; 3.644 imgs | Não (anomalias lógicas) | CC BY-NC-SA 4.0 | Formulário ([MVTec](https://www.mvtec.com/company/research/datasets/mvtec-loco)) | Só para discutir a limitação lógica |
| BTAD [P] | 3 produtos; ~2.830 imgs [NV] | Não | CC BY-NC-SA 4.0 (segundo o anomalib) | zip uniud ([anomalib](https://raw.githubusercontent.com/open-edge-platform/anomalib/main/src/anomalib/data/datamodules/image/btech.py)) | Opcional |
| KolektorSDD2 [V] | 3.335 imgs (356 defeituosas) | Não | CC BY-NC-SA 4.0 | [ViCoS](https://www.vicos.si/resources/kolektorsdd2/) | Pouco útil (origem supervisionada) |
| DAGM 2007 [V] | 10 conjuntos sintéticos em tons de cinza | Não | CC BY 4.0 | E-mail após formulário ([HCI](https://hci.iwr.uni-heidelberg.de/node/3616)) | Pouco útil |
| PKU-GoodsAD [V/NV] | 6.124 imgs, 484 produtos | Variação de pose/embalagem | [NV] | [NV] ([arXiv](https://arxiv.org/abs/2307.04956)) | Narrativa de bens de consumo, se acessível |
| Real-IAD [V] | 30 cat.; ~150k imgs; **53 GB** (1024 px) / 507 GB | Multivista | Licença dos dados não informada | HF ([projeto](https://realiad4ad.github.io/Real-IAD/)) | Inviável localmente |
| Real-IAD D³, Real-IAD Variety, MANTA, Kaputt [V/P] | Dezenas a centenas de milhares de imagens | D³ tem estéreo fotométrico | Variadas/[NV] | HF/projetos | Fora do escopo do laptop |

Para um Mac Apple Silicon, a recomendação é baixar o MVTec AD por categoria. Bottle (148 MB), Screw (186 MB), Pill (262 MB) e Hazelnut (588 MB) cobrem objetos e um alimento, e Grid ou Tile (153 / 335 MB) cobrem texturas. Do MVTec AD 2, os cenários leves são **Vial (0,77 GB), Fruit Jelly (1,2 GB), Sheet Metal (1,53 GB), Wall Plugs (2,05 GB) e Can (2,65 GB)**, cerca de 8,2 GB no total. Fabric (10 GB), Rice (6,29 GB) e Walnuts (5,88 GB) ficam para depois ([downloads](https://www.mvtec.com/company/research/datasets/mvtec-ad-2/downloads)). O VisA entra como **validação externa** com baselines publicados; os subconjuntos alimentícios são cashew, chewing gum, fryum, pipe fryum e macaroni. O **plano B** depende do que se descobrir no download do MVTec AD 2. Se o TEST_public não identificar a condição de luz e o servidor não devolver FAR e taxa de defeito perdido no nível de imagem para um limiar submetido (não verificado), a ablação de iluminação deve ser feita com Eyecandies, que tem iluminação controlada por amostra, ou com perturbações fotométricas sintéticas (brilho, gama, temperatura de cor) aplicadas ao MVTec AD/VisA. Thai & Anh já usaram esse segundo caminho, o que reduz a novidade dele ([arXiv](https://arxiv.org/html/2610.00236)). As imagens do MVTec AD 2 têm de 2 a 4 Mpx e são reduzidas para 448–672 px, então defeitos pequenos (sheet metal, fabric) podem sumir. Essa é uma limitação conhecida dos métodos por patch e pesa mais no Mac, onde o custo do ViT cresce com a resolução (inferência). Todas as licenças MVTec são não comerciais. A dissertação deve declará-las e não apresentar os resultados como produto. O anomalib traz loaders para MVTec AD, MVTec AD 2, VisA, MPDD, BTech, Kolektor, LOCO, Real-IAD e Kaputt ([anomalib](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/data/datamodules/image/index.html)).

| Referência de dataset | Status | Onde entra |
|---|---|---|
| Bergmann, Fauser, Sattlegger, Steger. *MVTec AD – A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR 2019; versão estendida: Bergmann, Batzner, Fauser, Sattlegger, Steger. IJCV 129(4):1038–1059, 2021 | Títulos [V]; autores/páginas/volume [NV] | MET |
| Heckler-Kram et al. *The MVTec AD 2 Dataset…* IJCV 134(4), 2026. doi:10.1007/s11263-026-02743-0 | [V] | MET + TR |
| Zou, Jeong, Pemula, Zhang, Dabeer. *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation* (VisA). ECCV 2022. arXiv:2207.14315 | [V] | MET (validação extra) |
| Bonfiglioli, Toschi, Silvestri, Fioraio, De Gregorio. *The Eyecandies Dataset for Unsupervised Multimodal Anomaly Detection and Localization*. ACCV 2022. arXiv:2210.04570 | [V] | MET (plano B) |
| Bergmann, Batzner, Fauser, Sattlegger, Steger. *Beyond Dents and Scratches…* (MVTec LOCO). IJCV 2022. doi:10.1007/s11263-022-01578-9 | [V] | TR (limitação lógica) |
| Jezek, Jonak, Burget, Dvorak, Skotak. *Deep learning-based defect detection of metal parts…* (MPDD). ICUMT 2021, pp. 66–71. doi:10.1109/ICUMT54235.2021.9631567 | Título/venue/DOI [V]; autores [NV] | MET (opcional) |
| Wang et al. *Real-IAD…* CVPR 2024, pp. 22883–22892 | [V] | TR |
| Höfer et al. *Kaputt*. arXiv:2510.05903 (ICCV 2025 a confirmar) | [V] arXiv | TR |
| Božič, Tabernik, Skočaj. *Mixed supervision for surface-defect detection…* (KolektorSDD2). Computers in Industry, 2021 | [V] (volume e prenomes não capturados) | TR (breve) |
| Mishra et al. *VT-ADL* (BTAD). IEEE ISIE 2021. arXiv:2104.10036 | Autores/arXiv [V]; título [NV] | opcional |
| MVTec 3D-AD (VISAPP 2022, doi:10.5220/0010865000003124); Real-IAD D³ (CVPR 2025, arXiv:2504.14221); Real-IAD Variety (arXiv:2511.00540); MANTA (CVPR 2025, arXiv:2412.04867); PKU-GoodsAD (arXiv:2307.04956, doi:10.1109/LRA.2024.3352358) | Parcial: ver lista de verificação | TR (breve) |

## Cinco ingredientes que nenhum trabalho combina formam a lacuna

A lacuna é **grande, específica e documentada pelos próprios autores do benchmark**. Cada ingrediente existe isoladamente. Há teoria conformal e de tolerância com garantias de FAR só com normais (Bates et al. 2023). Há variantes LOO e cross-conformal para dados escassos (Hennhöfer & Preisach). Há EVT para caudas (SPOT). Há um preprint de certificação few-shot com DINOv2 que termina com "mudanças reais" como trabalho futuro (Thai & Anh 2026). E há um benchmark com iluminação real que exige limiar só com normais e cuja regra oficial falha na família de memória (MVTec AD 2). O que não foi encontrado é um estudo que reúna os cinco: **(i)** o AnomalyDINO com N = 1 a 20 imagens normais; **(ii)** comparação de regras de limiar só com normais (máximo, média + kσ, quantil conformal LOIO, limite condicional/PAC, EVT em patches); **(iii)** FAR e taxa de defeito perdido no ponto de operação, em vez de AUROC; **(iv)** mudança real de iluminação (MVTec AD 2 TEST_priv,mix/TEST_public); **(v)** a distribuição dos resultados ao longo de muitos sorteios aleatórios das N imagens. A pesquisa também não achou nenhum resultado few-shot de qualquer método no MVTec AD 2, nenhuma medição de quanto os escores normais do DINOv2 + kNN sobem sob iluminação real, e nenhum estudo de recalibração online (SPOT/DSPOT ou conformal adaptativo) em inspeção visual com drift de iluminação.

Três ressalvas evitam reivindicar novidade demais. Primeiro, os dois trabalhos mais próximos (Thai & Anh; Deng) são **preprints de 2026**. A dissertação precisa citá-los e posicionar a contribuição na *combinação* few-shot + AnomalyDINO + iluminação real + FAR e taxa de defeito perdido. Segundo, o **SPARC** (arXiv:2608.18585) tem um título que coincide com a pergunta. **Lido em 05/12/2026 [V] (preprint):** calibra as features (projeta fora um subespaço estimado com k ≤ 8 normais do lote), não o limiar; reporta só AUROC e AU-PRO, sem FAR nem taxa de defeito perdido num ponto de operação, e sem garantia; usa AnomalyDINO, MVTec AD 2 e AeBAD-S, com 5 seeds. Não ocupa a lacuna; é complementar. Se ele já cobrir iluminação real, a lacuna encolhe para "AnomalyDINO + MVTec AD 2 + N até 20". Terceiro, o placar do MVTec AD 2 e os relatórios do VAND 3.0 não foram consultados. A busca rodou por cerca de 18 consultas no tema de limiar, e workshops CVPR/ICCV 2026 podem ter escapado. Do lado positivo, as hipóteses que a teoria prevê podem ser testadas e falseadas. **H1**: com N ≤ 10, toda regra só com normais tem piso de FAR ≈ 1/(N+1) em dados da mesma distribuição e grande variância entre sorteios. **H2**: sob iluminação nova, os escores normais sobem, e um limiar fixo aumenta o FAR numa magnitude que depende do método. **H3**: agregar escores de patches ou ajustar uma cauda GPD dá controle mais fino do FAR que estatísticas de ordem no nível de imagem, mas sem garantia formal.

## O protocolo experimental precisa de LOO, muitos sorteios e normais separados para medir FAR

Seis implicações práticas saem das evidências e devem entrar na Metodologia. A primeira é a **baseline obrigatória**: a regra do MVTec AD 2, média + 3σ dos escores das imagens normais de validação ([arXiv](https://arxiv.org/abs/2503.21622v1)). Ela deve ser aplicada em duas versões. A versão fiel usa nível de pixel com o máximo como escore de imagem, como no artigo. A versão adaptada usa o escore top-1% de imagem do AnomalyDINO. Entra também o máximo dos normais (o fallback do anomalib) como segunda baseline. A segunda implicação é o **leave-one-image-out**. Como as N imagens *são* o banco, cada escore de calibração vem de um banco com N−1 imagens, e **todas as rotações aumentadas da imagem retirada também saem do banco**, senão a imagem "vaza" por suas próprias rotações (inferência a partir do desenho do método). O viés resultante é conservador: banco menor, escores maiores, limiar mais alto, FAR menor e mais defeitos perdidos. Isso deve ser declarado. Com **N=1 o LOO é impossível**. As saídas possíveis são um limiar transferido de outras categorias (a rota CRESS de Thai & Anh, que eles mostram ser difícil de certificar), o uso de normais extras de validação quando a fábrica os tiver, ou reportar N=1 apenas com regras heurísticas, marcando-o como regime sem garantia. Com N=2, σ é estimado com dois pontos e a média + 3σ fica instável. A terceira implicação é **sortear muitas vezes**. Como o FAR realizado de uma calibração segue Beta(1, N), uma única seed não informa nada. Os resultados devem vir como distribuição (mediana, quantis e a P(FAR > alvo)) sobre dezenas de sorteios das N imagens por categoria. O AnomalyDINO original usa 3 seeds e o SubspaceAD 5, poucas para essa pergunta ([GitHub](https://github.com/dammsi/AnomalyDINO); [SubspaceAD](https://arxiv.org/html/2602.23013v3)).

A quarta implicação é **medir o FAR com normais que não estão no suporte**. O TEST_public do MVTec AD 2 tem poucas imagens normais nos cenários leves: Vial 35, Fruit Jelly 20, Sheet Metal 24, Wall Plugs 60, Can 72 ([arXiv](https://arxiv.org/html/2503.21622v1)). Com 20 normais, o FAR só se mede em degraus de 5%. Os normais de treino que não foram sorteados (137 a 432 por cenário) e a pasta `validation/good` servem para estimar o FAR na distribuição de origem com centenas de imagens. A taxa de defeito perdido e o FAR sob iluminação nova dependem do TEST_public ou do servidor (inferência a partir das contagens). A `validation/good` também permite comparar a calibração "LOO nas N" com uma calibração "normais extras", que funciona como teto prático. A quinta implicação é **alinhar a grade de N**. Incluir 4, 8 e 16 além de 1, 2, 5, 10 e 20, ou ao menos reproduzir 1 e 2, permite ancorar a replicação nos números publicados (96,6 / 96,9 no MVTec AD a 672 px) antes de entrar no MVTec AD 2. A sexta implicação vale para o **pipeline de produção**. O onboarding de produto segue a sequência captura de N normais → teste de máscara/qualidade → banco com rotações → calibração LOO → registro da versão (banco + configuração + limiar + hashes das imagens + estatísticas de referência do monitor) com alias `champion`. O monitor combina escores (KS/Wasserstein contra a janela de referência) com embeddings (classificador de domínio, AUC > 0,55, ou PCA ±3σ como padrões de ferramenta). A remediação de drift acrescenta normais aprovados por humano ao banco e gera nova versão. O *ML Test Score* serve para autoavaliar o protótipo ([Google Research](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)). Na serving local, use `--faiss_on_cpu` e meça a latência no próprio Mac, porque os 60 ms publicados são de uma A40 ([arXiv PDF v3](https://arxiv.org/pdf/2405.14529v3)).

## Conclusão

A contribuição mais forte que a dissertação pode reivindicar não é um detector melhor. É **um mapa honesto do que se pode prometer à fábrica com N imagens**. A teoria já fixa o teto: nenhuma regra só com normais garante FAR abaixo de 1/(N+1) sem suposições extras, e com N=20 um terço das calibrações passa de 5%. O MVTec AD 2 já mostra que a regra ingênua falha justamente na família do AnomalyDINO. O que falta medir é quanto cada regra (máximo, média + kσ, conformal, PAC, EVT em patches) perde ou ganha nesse teto, com a variância real entre sorteios e sob iluminação nova de verdade. Esse resultado tem valor prático direto: diz ao engenheiro de onboarding se 5 imagens bastam ou se é preciso exigir 20, e quanto de falso alarme esperar até lá. Também tem valor de MLOps, porque transforma o limiar num artefato versionado com garantia estatística explícita, e não num número mágico.

A segunda implicação é que monitorar e calibrar são o mesmo problema visto em dois tempos. O mesmo escore normal que calibra o limiar no onboarding é a variável que o monitor de drift vigia em produção, e a mesma cauda que a EVT ajusta é a que sobe quando a luz muda. Uma arquitetura que guarda, por versão, a distribuição de referência dos escores LOO ganha de graça o baseline do monitor e um critério objetivo de recalibração. A regra de triagem inspirada em ShiftSplit-AD/NFAD (subida difusa indica drift, cauda esparsa indica defeito) é a hipótese mais original que o lado de produção pode testar no MVTec AD 2.

## Verificar antes de citar

- **SPARC (arXiv:2608.18585)**: ler integralmente. Pode cobrir calibração few-shot sob mudança e reduzir a lacuna.
- **Placar do MVTec AD 2 / relatórios do VAND 3.0 (CVPR 2025)**: checar se há resultados few-shot ou do AnomalyDINO no TEST_priv,mix.
- **Servidor do MVTec AD 2**: confirmar quais métricas devolve (FAR e taxa de defeito perdido por imagem? limiar submetido?) e se os nomes de arquivo do TEST_public indicam a iluminação.
- **MVTec AD 2, interpretação da Tabela 12**: confirmar que o F1 de imagem de 8,0 do PatchCore decorre de limiar alto demais (revocação baixa).
- **AnomalyDINO**: DOI no IEEE Xplore e páginas da WACV 2025.
- **PatchCore, SPADE, PaDiM, DINO, DINOv2 (venue TMLR 2024), DINOv3 (ID arXiv:2508.10104), WinCLIP**: dados bibliográficos completos.
- **MuSc, GraphCore, FastRecon, RegAD, AnomalyCLIP, PromptAD, InCTRL, AnomalyGPT, APRIL-GAN**: autores, venue, páginas.
- **IIPAD**: título e autores. **ADP**: referência completa. **Sea-CLIP**: lista de autores.
- **SubspaceAD**: confirmar se saiu na CVPR 2026. **AD-DINOv3**: venue; dois repositórios com donos diferentes.
- **Hennhöfer & Preisach (2402.16388 e 2603.23205)**: prenomes e venue.
- **Laxhammar & Falkman 2015; Angelopoulos & Bates; Tibshirani et al. 2019; Siffer et al. 2017 (SPOT); Gibbs & Candès 2021; Barber et al. 2023; Vovk 2012; Wilks 1941**: DOIs e páginas.
- **Shen & Liu**: confirmar a versão em *Mathematics* 13(15):2430.
- **Sculley et al. 2015** (páginas/URL), **Kreuzberger et al. 2023** (vol. 11, pp. 31866–31879, DOI), **Paleyes et al. 2022** (ACM CSUR 55(6), art. 114, DOI), **Shankar et al.** (publicação em CSCW?), **Breck et al. 2017** (páginas 1123–1132), **Johnson et al. 2021** (FAISS GPU).
- **Lipton et al. 2018 (BBSD); Gretton et al. 2012 (MMD)**: dados bibliográficos.
- **AeBAD** (periódico *Advanced Engineering Informatics*?), **FiCo** (AAAI 2025?), **RAD** (venue), **UCAD** (lista de autores), **Costanzino et al.** (CVPRW 2024), **anomalib** (ICIP 2022 e autores).
- **alibi-detect**: licença atual (Business Source License?) antes de recomendar em produção.
- **MLflow**: depreciação dos "stages" em favor de aliases.
- **MVTec AD**: autores e páginas (CVPR 2019, pp. 9592–9600?), IJCV 129(4):1038–1059 (2021); divisão do teste (467 boas / 1.258 defeituosas?); número de normais de treino por categoria.
- **VisA**: tamanho (~1,8 GB?) e resolução. **Eyecandies**: licença e tamanho. **MPDD**: termos da licença, categorias, contagens. **BTAD**: título do VT-ADL, contagens. **PKU-GoodsAD**: venue (IEEE RA-L 2024?) e download. **MVTec 3D-AD**: inclusão de Xin Jin entre os autores. **Kaputt**: venue ICCV 2025 e licença no HF. **MANTA, Real-IAD D³, Real-IAD Variety**: autores, licença, tamanho.
- **Desempenho em Apple Silicon** (CPU/MPS do PyTorch, FAISS em CPU): não há fonte; medir.
- **Survey de AD industrial (2024–2026)** para abrir o capítulo de TR: não encontrado, ainda falta procurar.

## Referências em BibTeX (dados centrais verificados)

Entradas abaixo têm autores, título, venue/ID e ano conferidos em fonte primária nesta pesquisa. Campos não conferidos (páginas, prenomes) foram omitidos ou marcados com `% TODO`. Preprints estão como `@misc` com nota.

```bibtex
@inproceedings{damm2025anomalydino,
  author    = {Damm, Simon and Laszkiewicz, Mike and Lederer, Johannes and Fischer, Asja},
  title     = {{AnomalyDINO}: Boosting Patch-Based Few-Shot Anomaly Detection with {DINOv2}},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2025},
  eprint    = {2405.14529},
  archivePrefix = {arXiv},
  url       = {https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html}
  % TODO: paginas e DOI IEEE nao verificados
}

@article{heckler2026mvtecad2,
  author  = {Heckler-Kram, Lars and Neudeck, Jan-Hendrik and Scheler, Ulla and K{\"o}nig, Rebecca and Steger, Carsten},
  title   = {The {MVTec AD 2} Dataset: Advanced Scenarios for Unsupervised Anomaly Detection},
  journal = {International Journal of Computer Vision},
  volume  = {134},
  number  = {4},
  year    = {2026},
  doi     = {10.1007/s11263-026-02743-0},
  note    = {Preprint: arXiv:2503.21622}
}

@inproceedings{gu2025univad,
  author    = {Gu, Zhaopeng and Zhu, Bingke and Zhu, Guibo and Chen, Yingying and Tang, Ming and Wang, Jinqiao},
  title     = {{UniVAD}: A Training-free Unified Model for Few-shot Visual Anomaly Detection},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  eprint    = {2412.03342},
  archivePrefix = {arXiv}
}

@inproceedings{zhai2026foundad,
  author    = {Zhai, Guangyao and Zhou, Yue and Deng, Xinyan and Heckler, Lars and Navab, Nassir and Busam, Benjamin},
  title     = {Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2510.01934},
  archivePrefix = {arXiv}
}

@misc{lendering2026subspacead,
  author = {Lendering, Camile and Akdag, Erkut and Bondarev, Egor},
  title  = {{SubspaceAD}: Training-Free Few-Shot Anomaly Detection via Subspace Modeling},
  year   = {2026},
  eprint = {2602.23013},
  archivePrefix = {arXiv},
  note   = {Preprint; venue (CVPR 2026?) nao confirmada}
}

@misc{yuan2025addinov3,
  author = {Yuan, Jingyi and Ye, Jianxiong and Chen, Wenkang and Gao, Chenqiang},
  title  = {{AD-DINOv3}: Enhancing {DINOv3} for Zero-Shot Anomaly Detection with Anomaly-Aware Calibration},
  year   = {2025},
  eprint = {2509.14084},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{khan2025adversarial,
  author = {Khan, Akib Mohammed and Krawczyk, Bartosz},
  title  = {Adversarially Robust Few-Shot Anomaly Detection with Vision Foundation Models},
  year   = {2025},
  eprint = {2510.13643},
  archivePrefix = {arXiv},
  note   = {Preprint; titulo da v2 (2026); v1 intitulada "Towards Adversarial Robustness and Uncertainty Quantification in DINOv2-based Few-Shot Anomaly Detection"}
}

@article{bates2023conformal,
  author  = {Bates, Stephen and Cand{\`e}s, Emmanuel and Lei, Lihua and Romano, Yaniv and Sesia, Matteo},
  title   = {Testing for Outliers with Conformal p-Values},
  journal = {The Annals of Statistics},
  volume  = {51},
  number  = {1},
  year    = {2023},
  doi     = {10.1214/22-AOS2244}
  % TODO: paginas
}

@misc{thai2026howmany,
  author = {Thai, Gia Huy and Anh, Nguyen Thai},
  title  = {How Many Categories Are Enough? Distribution-Free Certification Limits for Few-Shot Anomaly Thresholds},
  year   = {2026},
  eprint = {2610.00236},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{deng2026falsealarm,
  author = {Deng, Jie},
  title  = {Distribution-free false-alarm calibration and chance-corrected spatial evaluation for industrial anomaly detection},
  year   = {2026},
  eprint = {2608.15090},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{hennhofer2026weighted,
  author = {Hennh{\"o}fer and Preisach},  % TODO: prenomes nao capturados
  title  = {Between Resolution Collapse and Variance Inflation: Weighted Conformal Anomaly Detection in Low-Data Regimes},
  year   = {2026},
  eprint = {2603.23205},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{shen2025conformalseg,
  author = {Shen, Cheng and Liu, Yuewei},
  title  = {Conformal Segmentation in Industrial Surface Defect Detection with Statistical Guarantees},
  year   = {2025},
  eprint = {2504.17721},
  archivePrefix = {arXiv},
  note   = {Versao em periodico (Mathematics 13(15):2430, doi:10.3390/math13152430) nao conferida}
}

@misc{anomalib_f1adaptive,
  author       = {{Open Edge Platform}},
  title        = {anomalib: F1AdaptiveThreshold (codigo-fonte)},
  howpublished = {\url{https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/metrics/threshold/f1_adaptive_threshold.py}},
  note         = {Acesso em: out. 2026}
}

@inproceedings{cao2023adshift,
  author    = {Cao, T. and Zhu, J. and Pang, G.},
  title     = {Anomaly Detection Under Distribution Shift},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {6511--6523},
  year      = {2023},
  doi       = {10.1109/ICCV51070.2023.00599}
}

@misc{cheng2024rad,
  author = {Cheng, Y. and Cao, Y. and Chen, R. and Shen, W.},
  title  = {{RAD}: A Comprehensive Dataset for Benchmarking the Robustness of Image Anomaly Detection},
  year   = {2024},
  eprint = {2406.07176},
  archivePrefix = {arXiv},
  note   = {Preprint; venue nao confirmada}
}

@misc{liao2025robustalign,
  author = {Liao, J. and Xu, X. and Su, Y. and Tu, R.-C. and Liu, Y. and Tao, D. and Yang, X.},
  title  = {Robust Distribution Alignment for Industrial Anomaly Detection under Distribution Shift},
  year   = {2025},
  eprint = {2503.14910},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{chen2024fico,
  author = {Chen, Z. and Luo, X. and Wang, W. and Zhao, Z. and Su, F. and Men, A.},
  title  = {Filter or Compensate: Towards Invariant Representation from Distribution Shift for Anomaly Detection},
  year   = {2024},
  eprint = {2412.10115},
  archivePrefix = {arXiv},
  note   = {Preprint; AAAI 2025 nao confirmado}
}

@misc{muhamath2026shiftsplit,
  author = {Muhamath, M. A. A. A.},
  title  = {{ShiftSplit-AD}: Separating Domain Shift from Defects in Foundation-Feature Visual Anomaly Detection},
  year   = {2026},
  eprint = {2608.27610},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{cao2026nfad,
  author = {Cao, D. and Nghiem, S. and Nguyen, P. and Rekimoto, J. and Wu, J.-C.},
  title  = {{NFAD}: Nuisance-Filtered Anomaly Detection Under Distribution Shift},
  year   = {2026},
  eprint = {2608.29112},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{yang2025cadic,
  author = {Yang, G. and Deng, Z. and Man, J.},
  title  = {{CADIC}: Continual Anomaly Detection Based on Incremental Coreset},
  year   = {2025},
  eprint = {2511.08634},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@inproceedings{rabanser2019failing,
  author    = {Rabanser, S. and G{\"u}nnemann, S. and Lipton, Z. C.},
  title     = {Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift},
  booktitle = {Advances in Neural Information Processing Systems 32 (NeurIPS)},
  year      = {2019},
  eprint    = {1810.11953},
  archivePrefix = {arXiv}
}

@inproceedings{breck2017mltestscore,
  author    = {Breck, E. and Cai, S. and Nielsen, E. and Salib, M. and Sculley, D.},
  title     = {The {ML} Test Score: A Rubric for {ML} Production Readiness and Technical Debt Reduction},
  booktitle = {Proceedings of the IEEE International Conference on Big Data (Big Data)},
  year      = {2017}
  % TODO: paginas (1123--1132?) nao verificadas
}

@misc{shankar2022operationalizing,
  author = {Shankar, S. and Garcia, R. and Hellerstein, J. M. and Parameswaran, A. G.},
  title  = {Operationalizing Machine Learning: An Interview Study},
  year   = {2022},
  eprint = {2209.09125},
  archivePrefix = {arXiv},
  note   = {Preprint; publicacao revisada nao confirmada}
}

@article{douze2025faiss,
  author  = {Douze, M. and Guzhva, A. and Deng, C. and Johnson, J. and Szilvasy, G. and Mazar{\'e}, P.-E. and Lomeli, M. and Hosseini, L. and J{\'e}gou, H.},
  title   = {The Faiss Library},
  journal = {IEEE Transactions on Big Data},
  volume  = {12},
  number  = {2},
  pages   = {346--361},
  year    = {2025},
  doi     = {10.1109/TBDATA.2025.3618474}
}

@misc{szklarzewski2026hitl,
  author = {Szklarzewski, M. and George, C. and Smithson, G. and Stokes, C. and Fulp, D. and Jones, W. M. and Wynn, B. and Ur, A. and Yesiloz, A. and Kallenbach, C. and Swartz, M. and DeBardeleben, N. and Chakrabarti, S.},
  title  = {From Benchmark Performance to Tool Deployment: Human-in-the-Loop Anomaly Detection},
  year   = {2026},
  eprint = {2608.07770},
  archivePrefix = {arXiv},
  note   = {Preprint}
}

@misc{mlflow_registry,
  author       = {{MLflow}},
  title        = {{MLflow} Model Registry},
  howpublished = {\url{https://mlflow.org/docs/latest/ml/model-registry/}},
  note         = {Acesso em: out. 2026}
}

@misc{evidently_embeddings,
  author       = {{Evidently AI}},
  title        = {Customize embedding drift},
  howpublished = {\url{https://docs.evidentlyai.com/metrics/customize_embedding_drift}},
  note         = {Acesso em: out. 2026}
}

@misc{nannyml_multivariate,
  author       = {{NannyML}},
  title        = {Multivariate drift detection},
  howpublished = {\url{https://nannyml.readthedocs.io/en/stable/how_it_works/multivariate_drift.html}},
  note         = {Acesso em: out. 2026}
}

@misc{alibidetect,
  author       = {{Seldon Technologies}},
  title        = {alibi-detect},
  howpublished = {\url{https://github.com/SeldonIO/alibi-detect}},
  note         = {Acesso em: out. 2026; verificar licenca}
}

@misc{anomalydino_code,
  author       = {Damm, Simon},
  title        = {{AnomalyDINO} -- repositorio oficial (Apache-2.0)},
  howpublished = {\url{https://github.com/dammsi/AnomalyDINO}},
  note         = {Acesso em: out. 2026}
}

@inproceedings{zou2022visa,
  author    = {Zou, Yang and Jeong, Jongheon and Pemula, Latha and Zhang, Dongqing and Dabeer, Onkar},
  title     = {{SPot-the-Difference} Self-Supervised Pre-training for Anomaly Detection and Segmentation},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2022},
  eprint    = {2207.14315},
  archivePrefix = {arXiv}
}

@article{bergmann2022loco,
  author  = {Bergmann, Paul and Batzner, Kilian and Fauser, Michael and Sattlegger, David and Steger, Carsten},
  title   = {Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization},
  journal = {International Journal of Computer Vision},
  year    = {2022},
  doi     = {10.1007/s11263-022-01578-9}
}

@inproceedings{wang2024realiad,
  author    = {Wang, Chengjie and Zhu, Wenbing and Gao, Bin-Bin and Gan, Zhenye and Zhang, Jiangning and Gu, Zhihao and Qian, Shuguang and Chen, Mingang and Ma, Lizhuang},
  title     = {{Real-IAD}: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {22883--22892},
  year      = {2024}
}

@inproceedings{bonfiglioli2022eyecandies,
  author    = {Bonfiglioli, Luca and Toschi, Marco and Silvestri, Davide and Fioraio, Nicola and De Gregorio, Daniele},
  title     = {The Eyecandies Dataset for Unsupervised Multimodal Anomaly Detection and Localization},
  booktitle = {Asian Conference on Computer Vision (ACCV)},
  year      = {2022},
  eprint    = {2210.04570},
  archivePrefix = {arXiv}
}

@misc{hofer2025kaputt,
  author = {H{\"o}fer, Sebastian and Henning, Dorian and Amiranashvili, Artemij and Morrison, Douglas and Tzes, Mariliza and Posner, Ingmar and Matvienko, Marc and Rennola, Alessandro and Milan, Anton},
  title  = {Kaputt},  % TODO: titulo completo do artigo
  year   = {2025},
  eprint = {2510.05903},
  archivePrefix = {arXiv},
  note   = {Venue ICCV 2025 a confirmar}
}

@article{bozic2021mixed,
  author  = {Bo{\v{z}}i{\v{c}} and Tabernik and Sko{\v{c}}aj},  % TODO: prenomes
  title   = {Mixed supervision for surface-defect detection: from weakly to fully supervised learning},
  journal = {Computers in Industry},
  year    = {2021}
  % TODO: volume, artigo, DOI
}

@misc{zhang2023pkugoodsad,
  author = {Zhang, Jian and Ding, Runwei and Ban, Miaoju and Yang, Ge},
  title  = {{PKU-GoodsAD}},  % TODO: titulo completo
  year   = {2023},
  eprint = {2307.04956},
  archivePrefix = {arXiv},
  doi    = {10.1109/LRA.2024.3352358},
  note   = {Venue (IEEE RA-L 2024) a confirmar}
}

@misc{wieler2007dagm,
  author       = {Wieler and Hahn and Hamprecht},  % TODO: prenomes
  title        = {Weakly Supervised Learning for Industrial Optical Inspection ({DAGM} 2007)},
  howpublished = {\url{https://hci.iwr.uni-heidelberg.de/node/3616}},
  year         = {2007}
}
```

## Referências não verificadas ou parcialmente verificadas (não usar em BibTeX sem conferir)

| Referência (como lembrada/encontrada) | Status | O que falta |
|---|---|---|
| Roth, Pemula, Zepeda, Schölkopf, Brox, Gehler. *Towards Total Recall in Industrial Anomaly Detection*. CVPR 2022. arXiv:2106.08265 | [NV] | Páginas, DOI |
| Cohen, Hoshen. *Sub-Image Anomaly Detection with Deep Pyramid Correspondences*. arXiv:2005.02357, 2020 | [NV] | Tudo |
| Defard, Setkov, Loesch, Audigier. *PaDiM…* ICPR Workshops 2021 (LNCS). arXiv:2011.08785 | [NV] | Volume LNCS, páginas |
| Caron et al. *Emerging Properties in Self-Supervised Vision Transformers*. ICCV 2021. arXiv:2104.14294 | [NV] | Autores completos, páginas |
| Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR 2024. arXiv:2304.07193 | [V] arXiv (05/12/2026) | Venue TMLR: OpenReview bloqueou a consulta automática; citado como preprint |
| Siméoni et al. *DINOv3*. arXiv:2508.10104, 2025 | [NV] (preprint) | ID e autores |
| Jeong, Zou, Kim, Zhang, Ravichandran, Dabeer. *WinCLIP*. CVPR 2023. arXiv:2303.14814 | [NV]/[P] | Páginas |
| Li, Huang, Xue, Zhou. *MuSc*. ICLR 2024 | [NV] | Tudo |
| Xie et al. *GraphCore*. ICLR 2023; Fang et al. *FastRecon*. ICCV 2023; Huang et al. *RegAD*. ECCV 2022 | [NV] | Autores, páginas |
| Chen, Han, Zhang. *APRIL-GAN* (relatório técnico VAND). arXiv:2305.17382 | [NV] (preprint) | Conferir no arXiv |
| Zhou, Pang, Tian, He, Chen. *AnomalyCLIP*. ICLR 2024; Li et al. *PromptAD*. CVPR 2024; Zhu, Pang. *InCTRL*. CVPR 2024; Gu et al. *AnomalyGPT*. AAAI 2024 | [NV] | Autores, páginas |
| IIPAD (ICLR 2025); ADP; Sea-CLIP (Guo et al., WACV 2026) | [P] | Título/autores |
| Mahalanobis PatchCore (2605.27748); InCTRLv2 (2604.04632); Res²CLIP (2605.16171); LiZAD (2607.01949); SPARC (2608.18585); BayPrAnoMeta (2601.19992); IAD-R1 (2508.09178); *Anomalous Samples for Few-Shot AD* (2507.23712) | [NV], não lidos (preprints) | Ler e conferir |
| Hennhöfer, Preisach. *Leave-One-Out-, Bootstrap- and Cross-Conformal Anomaly Detectors*. arXiv:2402.16388 | [P] | Prenomes, venue |
| Laxhammar, Falkman. *Inductive conformal anomaly detection…* Ann. Math. Artif. Intell. 74:67–94, 2015. doi:10.1007/s10472-013-9381-7 | [NV] | Conferir DOI |
| Angelopoulos, Bates. *A Gentle Introduction to Conformal Prediction…* arXiv:2107.07511; FnT ML 2023 | [NV] | Dados do FnT |
| Tibshirani, Barber, Candès, Ramdas. *Conformal Prediction Under Covariate Shift*. NeurIPS 2019. arXiv:1904.06019 | [NV] | Conferir |
| Siffer, Fouque, Termier, Largouët. *Anomaly Detection in Streams with Extreme Value Theory*. KDD 2017. doi:10.1145/3097983.3098144 | [NV] | Conferir DOI e páginas |
| Gibbs, Candès (NeurIPS 2021); Barber, Candès, Ramdas, Tibshirani (Ann. Statist. 2023); Angelopoulos et al. (*Learn then Test*; *Conformal Risk Control*, ICLR 2024); Fisch et al. (ICML 2021); Vovk (ACML 2012); Wilks (1941) | [NV] | Tudo |
| *nonconform*. arXiv:2605.13642 | [P] (preprint) | Autores |
| Sculley et al. *Hidden Technical Debt in Machine Learning Systems*. NIPS 2015, pp. 2503–2511 | [P] | Páginas, URL |
| Kreuzberger, Kühl, Hirschl. IEEE Access 11:31866–31879, 2023. doi:10.1109/ACCESS.2023.3262138 | [P] | Volume, páginas, DOI |
| Paleyes, Urma, Lawrence. ACM CSUR 55(6), art. 114, 2022. doi:10.1145/3533378 | [P] | Venue e DOI |
| Lipton, Wang, Smola. *Detecting and Correcting for Label Shift with Black Box Predictors*. ICML 2018 | [NV] | Conferir |
| Gretton, Borgwardt, Rasch, Schölkopf, Smola. *A Kernel Two-Sample Test*. JMLR 13:723–773, 2012 | [V] (página do JMLR, 05/12/2026: v. 13, n. 25, p. 723–773) | — |
| Johnson, Douze, Jégou. *Billion-scale Similarity Search with GPUs*. IEEE TBD 7(3):535–547, 2021 | [NV] | Conferir |
| Akcay et al. *Anomalib: A Deep Learning Library for Anomaly Detection*. arXiv:2202.08341 (ICIP 2022?) | [P] | Autores completos, venue |
| Zhang, Zhao, Zhang, Sun, Chen. *Industrial Anomaly Detection with Domain Shift…* (AeBAD). arXiv:2304.02216 | [P] | Versão em periódico |
| Liu et al. *Unsupervised Continual Anomaly Detection with Contrastively-Learned Prompt* (UCAD). AAAI 2024 | [P] | Autores |
| Costanzino et al. *Test Time Training for Industrial Anomaly Segmentation*. CVPRW 2024. arXiv:2404.03743 | [P] | Páginas |
| *Unsupervised industrial anomaly detection using paired well-lit and low-light images*. JCDE 12(5), 2025 | [NV] | Autores |
| Bergmann, Fauser, Sattlegger, Steger. *MVTec AD…* CVPR 2019; Bergmann, Batzner, Fauser, Sattlegger, Steger. IJCV 129(4):1038–1059, 2021 | CVPR 2019 [V] (Crossref, 05/12/2026: p. 9584–9592, doi:10.1109/CVPR.2019.00982); IJCV 2021 [P] | IJCV: autores, páginas, volume |
| Jezek, Jonak, Burget, Dvorak, Skotak. MPDD. ICUMT 2021, pp. 66–71. doi:10.1109/ICUMT54235.2021.9631567 | [P] | Lista de autores |
| Mishra, Verk, Fornasier, Piciarelli, Foresti. *VT-ADL…* (BTAD). IEEE ISIE 2021. arXiv:2104.10036 | [P] | Título |
| Bergmann, (Jin?), Sattlegger, Steger. *The MVTec 3D-AD Dataset…* VISAPP 2022, pp. 202–213. doi:10.5220/0010865000003124 | [P] | Lista de autores |
| Zhu et al. *Real-IAD D³*. CVPR 2025. arXiv:2504.14221; Zhu, Wang, Gao et al. *Real-IAD Variety*. arXiv:2511.00540 (preprint); Fan et al. *MANTA*. CVPR 2025. arXiv:2412.04867 | [P] | Autores completos, licenças |
