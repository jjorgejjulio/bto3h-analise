# Análise B± → h± h⁺ h⁻ no Run 3 (2025): passo a passo

Este documento descreve a análise inteira como ela está no código hoje (dezembro de 2026). Para cada etapa ele diz o que é feito, por que, onde está o código, onde está a configuração e onde ficam os resultados. Os arquivos de `codeMD/` são anteriores e têm partes desatualizadas (variáveis do MVA, regra do veto, parâmetros). Em caso de diferença, vale este documento.

## Índice

0. [Canais, níveis e mapa das pastas](#0-canais-níveis-e-mapa-das-pastas)
1. [Como rodar](#1-como-rodar)
2. [Dados e MC de entrada](#2-dados-e-mc-de-entrada)
3. [Reconstrução: escolha do káon e massas](#3-reconstrução-escolha-do-káon-e-massas)
4. [Seleção → L2](#4-seleção--l2)
5. [Cross-feed (misID entre canais)](#5-cross-feed-misid-entre-canais)
6. [PID tight → L3](#6-pid-tight--l3)
7. [Veto do D⁰ → L4](#7-veto-do-d⁰--l4)
8. [sPlot e correção do MC](#8-splot-e-correção-do-mc)
9. [MVA (BDT) → L5](#9-mva-bdt--l5)
10. [Modelo de massa do B](#10-modelo-de-massa-do-b)
11. [Fit final](#11-fit-final)
12. [Plots finais e tabelas de eficiência](#12-plots-finais-e-tabelas-de-eficiência)
13. [Notebook final (fit como na nota do Run 2)](#13-notebook-final-fit-como-na-nota-do-run-2)
14. [Decisões e mudanças recentes](#14-decisões-e-mudanças-recentes)

---

## 0. Canais, níveis e mapa das pastas

| canal | decaimento | traços (p1, p2, p3) |
|---|---|---|
| `KPIPI` | B± → K± π⁺ π⁻ | K±, π±, π∓ |
| `KKK` | B± → K± K⁺ K⁻ | K±, K±, K∓ |
| `PIPIPI` | B± → π± π⁺ π⁻ | π±, π±, π∓ |
| `KPIK` | B± → π± K⁺ K⁻ | K±, π±, K∓ |
| `PPK`, `PPPI` | B± → p p̄ h± | desligados |

Nas tuplas, p1 e p2 têm a carga do B e p3 tem a carga oposta. Todas as massas estão em MeV/c².

**Níveis dos dados.** Cada nível é um arquivo ROOT por amostra (período e polaridade no dado, semana no MC), gravado em `<data_root>/<CH>/<ETAPA>/`. O `data_root` é `output.data_root` do `configs/paths.yaml`: `/courses/analises/Jorge_data` no servidor, porque `/focus` é só leitura.

| nível | conteúdo | pasta |
|---|---|---|
| L2 | seleção + PID loose | `PID_LOOSE/l2_*` (temporário: o Snakemake apaga depois que o L3 usou) |
| L3 | L2 + PID tight | `PID_TIGHT/l3_*` |
| L4 | L3 + veto do D⁰ | `VETO/l4_*` |
| L5 | L4 + score do BDT | `MVA/APPLY/l5_*` |
| final | L5 com o corte do BDT | `MVA/FINAL/l5_*_mvacut*` |

**Mapa do código** (`Analysis/`):

```
study_selections/FINAL/        pipeline principal
  Snakefile                    orquestra tudo, inclusive o MVA e o fit final
  run_pipeline.sh              apaga os resultados velhos e roda tudo (snakemake --forceall)
  configs/paths.yaml           entradas, saídas, etapas da seleção, janelas de massa, etapas ligadas por canal
  configs/<etapa>/             cortes e configurações de cada etapa (YAML)
  steps/                       um script por etapa (chamados pelo Snakefile)
  utils_selections/            funções das etapas (leitura, cortes, fits, plots)
  fits/                        modelo de massa do B (bmass.py, mass_model.yaml)
  notebook/                    estudos que justificaram as escolhas (D⁰, PID tight, ...) e o final_notebook
MVA/                           BDT: treino, aplicação, escolha do corte (mva.yaml)
FINAL_FIT/                     fit final por carga e bloco de run (final_fit.yaml)
limpar_resultados.sh           apaga tudo o que o pipeline gerou (protege as pastas de entrada)
guardar_pos_mva.sh             guarda o resultado pós-MVA para o notebook final e apaga o resto
```

**Resultados (plots e YAMLs):** `study_selections/FINAL/RESULTS_<CH>/` (seleção, PID, veto, sPlot), `study_selections/FINAL/final_mass/`, `study_selections/FINAL/CROSSFEED_EFFICIENCY/`, `MVA/RESULTS_MVA/<CH>/` e `FINAL_FIT/RESULTS_FINAL_FIT/<CH>/`.

---

## 1. Como rodar

No servidor, em `Analysis/study_selections/FINAL`:

```bash
bash run_pipeline.sh -n      # só lista as etapas que rodariam
bash run_pipeline.sh 32      # apaga resultados e dados velhos e roda tudo com 32 núcleos (log em run_all.log)
grep 'steps (' run_all.log | tail -1     # progresso
tail -f run_all.log                      # log em tempo real
```

- **O que roda.** O `run_pipeline.sh` roda exatamente as etapas marcadas `true` em `active_channels` do `paths.yaml`. Uma etapa `false` não tem regra no Snakefile: o que ela produziria precisa já estar no disco.
- **Núcleos.** O número que você passa é o `-j` do Snakemake, ou seja, quantos núcleos ele pode usar no total. O sPlot, o PID tight e o MVA pedem 16 threads cada (`resources.n_threads`). Com `-j 32`, rodam dois desses ao mesmo tempo. A seleção roda uma por vez, por causa da RAM.
- **Retomar depois de uma queda.** Não use o `run_pipeline.sh`, porque ele apaga tudo antes de começar. Use:
  ```bash
  snakemake --unlock
  nohup snakemake -j 32 --rerun-incomplete >> run_all.log 2>&1 &
  ```
- **Guardar o resultado antes de rodar de novo:** `bash ../../guardar_pos_mva.sh` move o dado e o MC pós-MVA e as amostras de cross-feed para `<data_root>/FINAL_NOTEBOOK/`. Depois disso ele apaga o resto com o `limpar_resultados.sh`. Ver a seção 13.

---

## 2. Dados e MC de entrada

**Configuração:** `configs/paths.yaml`, bloco `input`.

- **Dado.** Colisões de 2025, sprucing 25r1, MagDown e MagUp (`input.data.samples`), em `/focus/data1000/JorgeJulio/dados2026/data`.
  - `fraction` mantém só uma fração dos eventos, escolhida pelo `EVENTNUMBER`, para ser reprodutível.
  - Até a rodada de 20/12/2026 o pipeline usava só MagDown com `fraction: 0.5`, para testar rápido. Agora está com as duas polaridades e `fraction: 1.0`.
  - A luminosidade dos plots é `integrated_luminosity_pb` × `fraction`.
- **MC.** Uma amostra por semana de condições (`mc_samples`: MagDown w21, MagUp w22–25, MagDown w28–36, MagUp w37–43, MagDown w43–45), para cada canal (`mc_tag`).
  - No `KPIPI`, a amostra `magup_w37_43` fica fora (`mc_samples_exclude`).
  - Os arquivos de MC não têm a árvore gerada (`MCDecayTree`). As eficiências "absolutas" usam como denominador os candidatos verdadeiros (truth-matched) antes de qualquer corte, que ficam no `.yaml` de cada amostra de cross-feed (`counts.mc_truth_src`).
- **Por que blocos de run.** Cada amostra de MC simula um período do detector. O sPlot e o fit final dividem o dado nos mesmos períodos, os "blocos de run" (seção 8), para comparar cada período com o MC certo.

---

## 3. Reconstrução: escolha do káon e massas

**Código:** `utils_selections/reconstruction.py` (`assign_kaon`, `recompute_two_body`) e `utils_selections/masses.py`.

- **Escolha do káon (KPIPI, KPIK).** Nos canais assimétricos, os dois traços de mesmo sinal são um K e um π, mas a tupla não os ordena pela espécie: o káon está em p2 em cerca de metade do sinal. O káon passa a ser o traço de mesmo sinal com **maior `PID_K`**. Quando ele está em p2, todas as branches `p1_* ↔ p2_*` e as massas são trocadas, e a coluna `KAON_IN_P2` marca a troca. Daí em diante, **p1 é sempre o káon**.
  - Por quê: sem isso, a massa do canal e o PID por traço misturam as duas atribuições, e a massa do B fica com uma reflexão.
- **Massas.** A massa de três corpos vem da tupla e cada canal usa a da sua hipótese: `B_M_KKK`, `B_M_Kpipi`, `B_M_KpiK`, `B_M_pipipi`. As massas de dois corpos (`B_M<ij>_<hipótese>`) são refeitas a partir dos momentos, tanto na hipótese do canal quanto nas de misID, que entram no veto do D⁰.

---

## 4. Seleção → L2

**Código:** `steps/step_selection.py`. **Configuração:** `selection.stages` do `paths.yaml`, que aponta para um YAML de cortes por etapa. **Resultados:** `RESULTS_<CH>/` (tabelas de eficiência no MC e na sideband, cut-flow, Dalitz por nível).

As etapas rodam na ordem abaixo, em dado e MC:

| etapa | cortes (Run 3) | arquivo | por quê |
|---|---|---|---|
| `jpsi_veto` (só KPIPI) | m(π⁺π⁻) fora de 3050–3140 MeV | `configs/jpsi/cuts_jpsi.yaml` | tira B → J/ψ K com J/ψ → μμ e os múons identificados como píons |
| `HLT1` | `B_Hlt1TrackMVADecision_TOS` ou `B_Hlt1TwoTrackMVADecision_TOS` | `configs/hlt1/cuts_hlt1.yaml` | trigger dominado pelo próprio sinal (TOS), com eficiência bem definida |
| `loose_sel` | ghost prob. < 0.5, ProbNN_μ < 0.5, ProbNN_e < 0.9 nos três traços | `configs/loose_sel/cuts_loose_sel.yaml` | tira traços fantasmas e léptons |
| `vertex_kinematics` | χ² do vértice do B < 4, DOCA máx. < 0.15 mm, IPχ²(B) < 10, FDχ²(B) > 500, DIRA > 0.99996, Σ IPχ² > 500, p_T(B) > 900 MeV, Σ p_T > 4000 MeV, Σ p > 20 GeV, m_corr ∈ (4500, 6500) MeV; por traço: IPχ² > 9, χ²/ndf do traço < 3, p_T > 500 MeV, p > 1500 MeV, 1.8 < η < 4.8 | `configs/vk/cuts_vk.yaml` | topologia de um B que voou e decaiu em três traços, longe do PV; aceitação do detector |
| `pid_loose` | todo káon com `PID_K > −5`; todo píon com `PID_K < 15` | `configs/pid_loose/cuts_<CH>.yaml` | PID frouxo e igual em todos os canais (como no notebook 09); o corte forte vem no PID tight |

- **MC.** O MC passa pelo truth-matching (`selection.mc_truth`: `BKGCAT == 0`).
- **Colunas gravadas.** O L2 grava só as colunas que as etapas seguintes usam (`selection.output_columns`).
- **Notebooks que justificaram os cortes:** `notebook/02_veto_muon_eficiencia_e_yield.ipynb`, `notebook/06_flight_distance.ipynb`, `notebook/07_corte_probnn_e.ipynb` e `notebook/09_pid_tight_produtos_fom.ipynb`.

---

## 5. Cross-feed (misID entre canais)

**Código:** `steps/step_crossfeed.py` e `utils_selections/crossfeed.py`. **Configuração:** `configs/crossfeed/crossfeed.yaml`.

- **O que é.** Um B → hhh de um canal (a origem) com um traço mal identificado aparece na massa de outro canal (o destino), deslocado do m_B. Isso é um **peaking background**.
- **Como é feito.** O MC verdadeiro da origem é reconstruído na hipótese do destino e passa pela seleção do destino. Isso dá a forma (fit de 2 Crystal Ball) e a eficiência.
  - `study`: até o PID loose. Entra no PID tight, porque a FOM conta o misID.
  - `final`: até o L4. Entra nos fits de massa.
- **Pares produzidos** (`produce`): KKK↔KPIK, KPIK↔KPIPI, KPIPI↔PIPIPI, KKK↔KPIPI e PIPIPI→KPIK.
- **Usados nos fits do pipeline** (`use_in_fits`):

  | canal | peakings |
  |---|---|
  | KKK | KPIPI, KPIK |
  | KPIPI | PIPIPI, KPIK |
  | KPIK | KKK, KPIPI |
  | PIPIPI | KPIPI |

  O notebook final segue a nota do Run 2 e põe também o KKK no KPIPI (seção 13).
- **Saídas:**
  - `<data_root>/CROSSFEED/<study|final>/<SRC>_<DST>.root` com um `.yaml` ao lado (contagens por etapa e arquivos de MC usados);
  - `CROSSFEED_EFFICIENCY/crossfeed_efficiency_<kind>.{yaml,csv,pdf}`;
  - `RESULTS_<DST>/CROSSFEED/fit_<SRC>_<DST>_<kind>.yaml`.

---

## 6. PID tight → L3

**Código:** `steps/step_pid_tight.py`, `utils_selections/pid_tight.py` e os plots em `utils_selections/plot_pid_tight.py`. **Configuração:** `configs/pid_tight/pid_tight.yaml`. O estudo de origem é o `notebook/09_pid_tight_produtos_fom.ipynb`, e o pipeline faz a mesma coisa.

- **Variáveis.** Uma por espécie de traço:
  - káon: `Pi_PID_KPI` = ProbNN_K × (1 − ProbNN_π);
  - píon: `Pi_PID_PIK` = ProbNN_π × (1 − ProbNN_K).

  Todos os traços da mesma espécie levam o mesmo corte.
- **FOM = S/√(S+B)** numa janela μ ± 2σ_eff do fit depois do PID loose:
  - S = S₀ × eficiência do MC de sinal;
  - B = combinatório (exponencial da sideband, 5500–5650 MeV, extrapolada para a janela) + misID (os peakings dentro da janela × a eficiência do corte no MC de misID).
- **Por que o misID entra.** O PID tight existe para matar o misID, que fica embaixo do pico e a sideband não vê.
- **Escolha do corte.** É o máximo da FOM. Se a FOM forma um platô já no corte mais solto, o corte é o fim do platô (`plateau`, `plateau_at`). No KPIK e no PIPIPI vale o máximo direto (`at_max`).
- **Plots** (`RESULTS_<CH>/PID_TIGHT/`): um plot por PDF.
  - O `07_sideband_fit_pid_tight` mostra a evolução dos cortes numa grade 2 × 3: sem corte, depois os cortes intermediários, até o ótimo.
  - O `08_misid_efficiency_maps` mostra as eficiências de misID lado a lado.

---

## 7. Veto do D⁰ → L4

**Código:** `steps/step5_charm_veto_study.py` (fits), `steps/step_veto_windows.py` (janelas de todos os canais de uma vez), `utils_selections/veto_config.py` e `utils_selections/veto_uniform.py` (regra), `steps/step_d0_veto_plots.py` (checagem). **Configuração:** `configs/veto/veto_<CH>.yaml` (variáveis e fits) e `configs/veto/veto_windows.yaml` (regra). O estudo de origem é o `notebook/04_veto_D0_largura_eff.ipynb`.

**Por que existe.** B → D⁰ h com D⁰ → hh' tem o mesmo estado final, mas não é charmless. Ele aparece como picos nas massas de dois corpos, de duas formas:
- **D⁰ verdadeiro:** na hipótese do canal, por exemplo m(K⁺π⁻) no KPIPI;
- **reflexão de misID:** com um traço mal identificado, por exemplo m(K⁺K⁻) com um K que era π.

**A regra:**
1. Fit do pico do D⁰ no L3 de cada canal e de cada variável → `RESULTS_<CH>/VETO/fit_results_<CH>.yaml`.
2. Para cada classe (verdadeiro ou misID), calcula-se o μ médio e o σ_eff médio dos fits bons de **todos** os canais. O `fit_quality` decide quem entra na média. Assim todos os canais usam a mesma largura física.
3. **Janela = [μ − (n + 2)σ, μ + nσ].**
   - `n_sigma` = 3; KPIK usa 4 e KPIPI usa 5 (`n_sigma_channel`).
   - O lado de baixo é 2σ mais largo (`low_tail_sigma`) por causa da cauda radiativa do D⁰, que deixava eventos logo abaixo de uma janela simétrica.
   - O KPIPI subiu de 4 para 5 porque ainda sobrava uma linha do D⁰ em m²(K⁺π⁻) no Dalitz.
4. **Strip.** Na classe verdadeira, a janela é estendida até a borda cinemática da reflexão de misID (1924.0 MeV se π → K, 1803.7 MeV se K → π), ± 2σ do misID (`strip_pad_sigma_mis`).
   - Por quê: eventos com p₁ ≈ p₂ escapam das duas variáveis de misID e formam uma faixa (strip) no Dalitz.
   - O KPIPI fica sem strip (`no_strip`).
5. O candidato passa se ficar fora de **todas** as janelas. `override` troca a janela de uma variável por uma fixa.

**Saídas:**
- L4 em `<data_root>/<CH>/VETO/l4_*`;
- `RESULTS_<CH>/VETO/veto_effective_<CH>.yaml` (janela, σ e fonte de cada variável);
- `veto_check_<CH>.yaml` (eficiências no MC, na sideband e no dado; comparação com o Run 2, que usava ±30/±60 MeV);
- `D0_veto_dalitz_<CH>_m13/m23.pdf` (zoom no Dalitz antes do veto, sem a strip e com o veto inteiro).

**Dalitz do dado e veto.** O Dalitz do dado (`final_mass`, MVA) usa os momentos com m(hhh) = m_B (`configs/dalitz/dalitz.yaml`, `data_mass_constraint`). O veto corta nas massas medidas. Um evento da banda lateral do B logo fora da janela pode, depois do vínculo, cair até ~2σ para dentro da faixa vetada no Dalitz. Isso é migração na borda, não D⁰.

---

## 8. sPlot e correção do MC

**Código:** `steps/step_splot.py`, `utils_selections/splot.py`, `utils_selections/mccorr.py` (Optuna), `utils_selections/mcreweight.py` e `utils_selections/runblocks.py`. **Configuração:** `configs/splot/splot.yaml`. **Resultados:** `RESULTS_<CH>/SPLOT/` (`splot_summary_<CH>.yaml`, plots de validação). Os pesos vão para `<data_root>`.

**Por que existe.** O BDT treina o sinal no MC. O MC não reproduz o dado em multiplicidade (`nLongTracks`), cinemática do B, variáveis do BDT nem na distribuição no Dalitz, que é gerado plano. Sem correção, o BDT aprende diferenças MC × dado em vez de sinal × fundo. A correção precisa de um alvo de sinal no dado, e esse alvo são os sWeights.

1. **Blocos de run.** Cada amostra de MC fica com o período dela no dado: os runs da mesma polaridade são divididos nos maiores buracos de `RUNNUMBER` (`run_blocks: {}` = automático).
2. **Em cada bloco.** A forma do sinal vem do MC do bloco. Faz-se o fit de massa do dado (seção 10) e os sWeights saem desse fit.
3. **Correção do MC.**
   - Primeiro `w_nLT`, um peso em bins de `nLongTracks`.
   - Depois **um GBReweighter por bloco**, com nLongTracks, p/p_T/η do B, as variáveis do MVA e o Dalitz juntos. O alvo é o dado com sWeights.
   - Os hiperparâmetros vêm do **Optuna**, que minimiza o χ²/ndf médio dado × MC das projeções fora do fold, mais penalidades para N_eff baixo e para pesos no teto. Ele começa pelos 3 melhores trials de 19/12, para depois de 12 trials sem melhora e roda no máximo 40 trials ou 1 h por canal.
   - Os 30% de teste nunca são vistos pelo Optuna.
   - Saídas: `w_mc` (peso do sinal no MVA), `w_mc_alt` (sistemática) e `w_acc` (eficiência, sem o Dalitz).
4. **Fechamento.** Um classificador fixo tenta separar dado e MC no teste. AUC ≈ 0.5 significa MC corrigido igual ao dado. No PIPIPI, por exemplo, a AUC foi de 0.851 para 0.4999.

O PID não entra em nada disso, porque não há PIDCalib para o Run 3 aqui.

---

## 9. MVA (BDT) → L5

**Código:** `MVA/mva_pipeline.py` e `MVA/mva/` (`training.py`, `apply.py`, `threshold.py`, `plots.py`). **Configuração:** `MVA/mva.yaml`. **Resultados:** `MVA/RESULTS_MVA/<CH>/{TRAIN,APPLY,THRESHOLD,FINAL}/`.

**Por que existe.** Depois da seleção ainda sobra muito combinatório. O BDT junta as variáveis de topologia e isolamento num só corte, mais eficiente que cortes retangulares.

**Amostras de treino:**
- **Sinal:** MC do L4 no intervalo do fit (5180–5500 MeV), pesado pelo `w_mc`. No treino, o `w_mc` acima do quantil 0.80 é cortado (`train_weight_cap`). As métricas usam o peso inteiro.
- **Fundo:** dado do L4 com m > 5500 MeV, sem as reflexões (|m(outra hipótese) − m_B| < 60 MeV).

**Variáveis** (iguais nos quatro canais):

| variável | descrição |
|---|---|
| `B_DELTAR_05_CC_CONE_ASYM_PT` | isolamento: assimetria de p_T num cone de 0.5 |
| `B_SUM_IPCHI2_OWNPV` | Σ IPχ² dos traços |
| `B_IPCHI2_OWNPV` | IPχ² do B |
| `B_VCHI2DOF` | χ²/ndf do vértice do B |
| `B_MAXDOCA` | DOCA máxima entre os traços |
| `LOG_FDCHI2` | log₁₀ FDχ² do B |
| `B_ETA` | η do B |
| `B_PT` | p_T do B |
| `LOG_MIN_IPCHI2` | log₁₀ do menor IPχ² dos traços |
| `MAX_GHOST` | maior ghost probability dos traços |
| `LOG_1M_DIRA` | log₁₀(1 − DIRA) |

Nenhuma variável é feita do momento das filhas (p, p_T dos traços, pointing), e nenhuma aparece junto com a versão χ² dela. Por quê: o momento das filhas carrega a posição no Dalitz, e o BDT esculpiria o Dalitz.

**Classificador:**
- `UGradientBoostingClassifier` do `hep_ml` com a `BinFlatnessLossFunction`: a perda tem um termo que deixa a eficiência do sinal plana no square Dalitz (m′, θ′), para o corte não criar estrutura no Dalitz.
- Parâmetros atuais (`ugb:`): `max_depth 3`, `learning_rate 0.05`, `subsample 0.5`, `min_samples_leaf 3000`, `flatness 10`, `flatness_bins 8`, até 100 mil eventos por classe.
- **k-fold.** 5 folds, com fold = `EVENTNUMBER % 5`. Cada candidato recebe o score do modelo que não o viu.
- **Early stopping.** 20% do treino de cada fold ficam como validação (nunca o fold de teste). O treino começa com 800 árvores; enquanto a log loss da validação ainda cai, treina de novo com o dobro, até 1600. Fica o número de árvores do mínimo (100 árvores sem melhorar = parou).

**Overtraining.** O plot `TRAIN/OVERTRAINING_<CH>` mostra o treino (histograma cheio) contra o teste (pontos), em log. A legenda traz o **KS test** de cada classe: a maior distância entre as distribuições acumuladas de treino e teste, em que 0 = mesma forma. O p-valor vai para o `model_meta.yaml`.

A regularização foi apertada duas vezes:
- **19/12:** KS do sinal de 0.10 no KPIK. Mudou para `learning_rate` 0.2 → 0.05, folhas 500 → 2000, `subsample` 0.7 → 0.5, flatness 50 → 20 e corte do peso no quantil 0.95.
- **20/12:** o fundo de teste batia com o treino, mas o **sinal** de teste ainda ficava 2–3× acima do treino na cauda de score baixo. Só duas coisas mexem só no sinal:
  - o `w_mc`, cujos poucos eventos de peso grande são decorados;
  - o termo de planura, que empurra para cima os eventos de sinal do treino com score baixo.

  Por isso o corte do peso foi para o quantil 0.80, a flatness para 10, as folhas para 3000 e o teto de árvores para 1600 (entre 1600 e 3200 árvores a AUC de teste só ganhava ~0.003).

**Escolha do corte** (`threshold`):
1. Fit do dado sem corte → janela μ ± 2σ_eff e S₀.
2. FOM = S/√(S+B), pelo mesmo método do PID tight: S = S₀ × eficiência do MC na janela; B = exponencial da sideband (5500–5650 MeV) extrapolada.
3. O corte é o da FOM máxima (ou `channels.<CH>.cut`).
4. Depois: fits de massa sem e com o corte, por bloco de run e todos juntos, e a razão do Dalitz com/sem o corte (dado no Dalitz, MC no square Dalitz).

**Saídas:**
- `apply`: score `XGB_PROB` em todo o L4 → `MVA/APPLY/l5_*`;
- `cut`: `XGB_PROB > corte` → `MVA/FINAL/l5_*_mvacut*`;
- `RESULTS_MVA/<CH>/FINAL/mva_cut_<CH>.yaml`, com a eficiência no dado e no MC.

---

## 10. Modelo de massa do B

**Código:** `fits/bmass.py` (numpy + iminuit). **Configuração:** `fits/mass_model.yaml`. É usado pelo sPlot, pelo threshold do MVA e pelo fit final.

- **Sinal:** Gaussiana + CB (cauda esquerda) + CB (cauda direita), com média comum. A forma vem do MC de sinal; no dado flutuam μ, um fator de largura comum (`scale`) e as caudas de `float_tails` do canal.
- **Combinatório:** exponencial. No KPIPI, soma de duas (`exp2`), mantida só se melhorar o −log L em mais de 3.
- **Peakings:** 2 CB de cada cross-feed (`peaks` do canal), com forma do MC. Com `peak_float`, o dado ajusta deslocamento, esticamento e largura em comum.
- **Intervalo:** 5180–5500 MeV em todos os canais (`range_mev`). O fit é binado com 1000 bins.
- **Simultâneo B⁻/B⁺:** cada espécie tem N e A_raw.

---

## 11. Fit final

**Código:** `FINAL_FIT/run_final_fit.py` e `FINAL_FIT/final_fit/` (`catfit.py`). **Configuração:** `FINAL_FIT/final_fit.yaml`. **Resultados:** `FINAL_FIT/RESULTS_FINAL_FIT/<CH>/`.

- **Entrada:** dado e MC depois do corte do BDT.
- **Fit simultâneo por categoria** = bloco de run × carga do B. Cada bloco usa a forma do sinal do MC dele.
  - Por categoria: μ e `scale`, porque o alinhamento muda com o período e com a carga (em MagDown, μ(B⁻) − μ(B⁺) ≈ 4.7 MeV).
  - Por carga: as caudas e larguras livres.
  - Comum aos blocos: rendimento por espécie e bloco e A_raw por espécie.
- **Plots:**
  - `mass/FIT_SIMULTANEOUS` (B⁻ | B⁺);
  - `mass/FIT_ALL`;
  - `blocks/` (cada bloco);
  - `charges/` (cada carga sozinha, com μ(B⁻) − μ(B⁺));
  - Dalitz por carga.

---

## 12. Plots finais e tabelas de eficiência

**Código:** `steps/step7_final_mass_plots.py`, `utils_selections/plot_final_mass.py`, `steps/step6_final_summary.py` e `utils_selections/dalitz.py`. **Saídas:** `study_selections/FINAL/final_mass/` e `RESULTS_<CH>/`.

- Massa do B em cada nível (L2 → L3 → L4 → MVA), em linear e log.
- Dalitz por nível (dado no Dalitz com m(hhh) = m_B; MC no square Dalitz m′ × θ′).
- Cut-flow e tabela de eficiência de cada corte no MC e na sideband.
- `final_cuts`: todos os cortes aplicados, na ordem.

**Estilo de todos os plots:**
- mplhep LHCb2, fontes grandes;
- "LHCb unofficial" quando há dado e "LHCb Simulation" quando é só MC (só no cabeçalho; legendas e eixos usam "MC");
- o decaimento em cima, à direita;
- sinal em azul, sideband em vermelho, nada cinza;
- B⁻ | B⁺ colados com o mesmo eixo y;
- y linear, a menos que log seja pedido.

---

## 13. Notebook final (fit como na nota do Run 2)

**Arquivo:** `study_selections/FINAL/notebook/final_notebook.ipynb`.

**Entrada:** `<data_root>/FINAL_NOTEBOOK/`, gravado pelo `Analysis/guardar_pos_mva.sh`. O script move para lá:
- o dado e o MC pós-MVA;
- as amostras de cross-feed até o L4, com os `.yaml` de contagem;
- o `mva_cut_<CH>.yaml`.

Depois ele apaga o resto dos resultados e dados. Assim o notebook continua funcionando enquanto o pipeline roda de novo do zero.

O notebook é autocontido (só numpy, uproot, iminuit, mplhep) e segue a seção 4 da nota do Run 2:

- **Massa** de cada canal e **Dalitz final** na região de sinal 5247–5315 MeV, com os momentos escalados para m(hhh) = m_B.
- **Fit estendido não binado, simultâneo B⁻/B⁺:**
  - **sinal:** Gaussiana + 2 CB. A forma vem do fit simultâneo do MC; no dado ficam fixos a₁, n₁, a₂, n₂, f_G e f_CB, e livres m₀, σ₁, σ₂ e σ_G.
  - **combinatório:** e^{b(m − m_min)}.
  - **peakings:** 2 CB do MC de misID, com fração **fixa**: f = (𝓑_bkg/𝓑_S) × (ε_bkg/ε_S), com os 𝓑 do PDG usados na nota. As eficiências são a fração dos candidatos verdadeiros do MC (truth-matched, antes de qualquer corte) que passam tudo, na janela do fit. A eficiência do BDT no misID é tomada como a do sinal do canal, porque as amostras de misID não têm as variáveis do BDT e o BDT só usa topologia do B. Como na nota, o Kππ no KKK fica livre.
  - **parcialmente reconstruídos:** Argus ⊗ Gaussiana com tudo livre (não há MC de 4 corpos). B → 4 corpos entra só na janela do Run 2; B_s → 4 corpos só no πKK.
- **Duas janelas:** 5160–5500 MeV e 5080–5580 MeV (a do Run 2).
- **Layout das Figs. 29–32 da nota:** MC em log com pull, dado em log com pull e dado em linear, com χ²/ndf e χ²/ndf(S) (S = 5200–5333 MeV) em cada painel.
- **Tabelas como as 14, 15, 23, 24 e 25 da nota:** frações, forma dos peakings, parâmetros do MC e do dado (com A_RAW e erros MINOS) e a integral de cada componente na região de sinal.

---

## 14. Decisões e mudanças recentes

| quando | o quê | por quê |
|---|---|---|
| 12/2026 | PID loose igual em todos os canais (K: `PID_K > −5`, π: `PID_K < 15`), igual ao notebook 09 | um só critério; o corte forte é o PID tight |
| 12/2026 | PID tight com FOM que conta o misID dentro da janela | o misID fica embaixo do pico e a sideband não vê |
| 19/12 | veto do D⁰ com largura média de todos os canais + strip | mesma física em todos os canais; fecha a faixa p₁ ≈ p₂ |
| 20/12 | janela do D⁰ 2σ mais larga embaixo; KPIK n = 4, KPIPI n = 5; strip ± 2σ do misID | cauda radiativa e eventos que sobravam na faixa do Dalitz |
| 19/12 | sPlot: Optuna começa dos 3 melhores trials, para após 12 sem melhora, no máximo 40 trials ou 1 h | a rodada anterior levava horas por canal sem ganhar nada |
| 19–20/12 | MVA regularizado (ver seção 9) | overtraining no sinal |
| 20/12 | cabeçalho "LHCb Simulation" só nos plots de MC; "MC" no resto | pedido para a dissertação |
| 20/12 | dado: MagDown + MagUp, 100% | rodada de produção (antes, metade do MagDown para testar) |
| 20/12 | `guardar_pos_mva.sh` + `final_notebook.ipynb` | brincar com o resultado pós-MVA enquanto o pipeline roda de novo |
