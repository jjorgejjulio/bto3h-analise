# 7. MVA (BDT) → L5

Pacote: `Analysis/MVA`. Entrada: `python mva_pipeline.py --channel <CH> [--step train|apply|threshold|cut|all]` (regra `mva_<CH>`, que roda tudo). Config única: `MVA/mva.yaml`.

## Etapas

| etapa | o que faz | saída |
|---|---|---|
| `train` | BDT em k-fold (`classifier: ugb`, o padrão, ou `xgboost`), com fold = `EVENTNUMBER % 5` | `RESULTS_MVA/<CH>/TRAIN/models/fold<k>.pkl` (uGB) ou `fold<k>.json` (XGBoost), `model_meta.yaml` e os plots |
| `apply` | score `XGB_PROB` em todo o L4 (dado e MC), cada candidato com o modelo do fold que não o viu; no MC também vão o `w_mc` e o `w_acc`, e nos canais não simétricos (KPIPI, KPIK) o square Dalitz do par 23, `SQDP_MPRIME` e `SQDP_THETAPRIME` (que seguem para os arquivos do `cut`) | `<data_root>/<CH>/MVA/APPLY/l5_<data\|mc>_<CH>__<amostra>.root` |
| `threshold` | FOM e pureza por corte (método do PID tight), fits de massa sem e com o corte, razão do Dalitz com/sem corte | `RESULTS_MVA/<CH>/THRESHOLD/threshold_<CH>.yaml` e os plots |
| `cut` | `XGB_PROB > corte` | `<data_root>/<CH>/MVA/FINAL/l5_<data\|mc>_<CH>_mvacut__<amostra>.root`, a entrada do fit final |

O nome do branch do score continua `XGB_PROB` (`score_branch`) com qualquer classificador, para o fit final e os notebooks não mudarem.

## Treino

- **Sinal:** o MC do L4 no intervalo do fit de massa, **pesado pelo `w_mc` do sPlot** (um GBReweighter por bloco com nLongTracks, Dalitz, cinemática, vértice e as variáveis do BDT; ver [06_splot.md](06_splot.md)). Os candidatos com `w_mc = 0` (fora dos blocos de run) saem. Com `signal_weights: none` o MC entra sem peso. No treino, o `w_mc` acima do quantil 0.99 é cortado (`train_weight_cap`), para poucos eventos de peso enorme não dominarem as árvores. As métricas (ROC, overtraining, eficiências) usam o peso inteiro.
- **Fundo:** o dado do L4 com m > 5450 MeV (`background.min_mev`), sem as reflexões (|m(outra hipótese) − m_B| < 60 MeV, `utils_selections/reflections.py`).
- As duas classes entram com o mesmo peso total.
- **Variáveis:** o mesmo set nos quatro canais, escolhido no estudo `MVA/notebooks/mva_feature_study.ipynb`. Os critérios:
  - nada muito correlacionado;
  - nunca uma variável junto com a versão χ² dela.

  | variável | descrição |
  |---|---|
  | `Pointing_PT` | Pointing: P sin θ / (P sin θ + Σ p_T das filhas), com θ e os p_T em relação à direção de voo do B |
  | `B_DELTAR_05_CC_CONE_ASYM_PT` | isolamento: assimetria de p_T num cone de 0.5 |
  | `B_SUM_IPCHI2_OWNPV` | Σ IPχ² dos traços |
  | `B_IPCHI2_OWNPV` | IPχ² do B |
  | `B_VCHI2DOF` | χ²/ndf do vértice do B |
  | `B_MAXDOCA` | DOCA máxima entre os traços |
  | `B_FDRHO` | distância de voo do B no plano transverso, do PV ao vértice de decaimento (construída: `hypot(B_END_VX − B_VX_OWNPV, B_END_VY − B_VY_OWNPV)`) |
  | `B_ETA` | pseudorrapidez do B |
  | `MAX_GHOST` | maior ghost probability dos três traços (construída: `max(p_i_TRGHOSTPROB)`) |

  As duas construídas ficam em `mva/features.py` e também no `utils_selections/splot.py`, porque o reweighter de cinemática + vértice do sPlot (o w_VK) as corrige.
- **uGB** (`classifier: ugb`): `UGradientBoostingClassifier` do `hep_ml` com a `BinFlatnessLossFunction`. A perda tem um termo que deixa a eficiência do sinal plana no square Dalitz (m′, θ′), para o corte não esculpir estrutura no Dalitz. Parâmetros (`ugb:`):
  - até 400 árvores (`n_estimators` é o máximo; o early stopping escolhe quantas ficam), `max_depth 3`, `learning_rate 0.1`, `subsample 0.7`, `min_samples_leaf 500`;
  - `flatness 50` (peso do termo de planura), `flatness_bins 8` (bins por eixo de m′ e θ′);
  - até `max_per_class` = 100k eventos por classe em cada treino.

  Cada treino usa um núcleo, então os 5 folds rodam em paralelo (joblib). O m′ e o θ′ servem só para a perda e não são variáveis do BDT.
- **Early stopping** (`ugb.early_stopping`): em cada fold, `validation_fraction` (20%) do treino fica de fora como validação; o fold de teste nunca entra nessa escolha. O uGB treina até `n_estimators` e fica com o número de árvores em que a log loss da validação parou de cair: para na primeira árvore em que as últimas `rounds` (25) não baixaram a log loss mais que `tol` (0.001) abaixo do melhor valor anterior, e fica com o mínimo até ali. O número de cada fold vai para `model_meta.yaml` (`n_trees`; `n_trees_max` = quantas foram treinadas).
- **XGBoost** (`classifier: xgboost`): o bloco `xgboost:` (300 árvores, `max_depth 3`, `learning_rate 0.05`, `subsample 0.8`, `colsample_bytree 0.8`, parada antecipada com 25 árvores).
- **Plots** (`TRAIN/`):
  - `ROC_<CH>`, `IMPORTANCE_<CH>` (gain), `CORRELATION_<CH>`, `FEATURES_<CH>`;
  - `OVERTRAINING_<CH>`: score do treino (histograma) × teste (pontos), com o **p-valor** do KS treino × teste em cada classe (tamanhos efetivos (Σw)²/Σw² por causa dos pesos). p pequeno = treino e teste diferentes = overtraining;
  - `LEARNING_LOGLOSS_<CH>`, `LEARNING_AUC_<CH>`: média dos 5 folds com todas as árvores treinadas, a linha do early stopping (média dos folds) e a faixa do menor ao maior fold. As curvas usam pesos com as duas classes de mesma soma, para treino e teste serem comparáveis (sem isso, a mistura sinal/fundo diferente das duas amostras muda o nível da log loss);
  - `SHAP_SUMMARY_<CH>` (beeswarm: um ponto por candidato, x = SHAP, cor = valor da variável) e `SHAP_IMPORTANCE_<CH>` (média de |SHAP| no sinal e na sideband). A amostra tem até `shap.n_per_class` = 2000 eventos do teste por classe, cada um com o modelo do fold que não o viu; o sinal é sorteado com probabilidade ∝ `w_mc`. O SHAP é calculado na resposta crua do BDT. No uGB é o TreeSHAP exato (path-dependent), implementado em `training.ugb_shap` porque o pacote `shap` não lê o modelo do hep_ml; o código confere que a soma dos SHAP mais a base dá o `decision_function` de cada evento.

  No `APPLY/`: `MVA_OUTPUT_<CH>`.

## Escolha do corte (`mva/threshold.py`)

1. Fit do dado sem corte (forma do sinal do MC sem peso, só os blocos de run). Dele saem a janela μ ± 2σ_eff e S₀, o sinal do fit na janela.
2. FOM = S/√(S+B) e pureza = S/(S+B), com `threshold.fom`:
   - **`sideband`** (o padrão, o método do PID tight): S(c) = S₀ · ε(c), com ε a fração do MC de sinal (× `w_mc`) na janela que passa o corte. B(c) = exponencial ajustada (ML, sem binar) na sideband do dado (`channels.<CH>.sideband_mev`), extrapolada para a janela. Com `lambda_fixed: true`, a inclinação é a do fit sem corte. A curva tem os 50 pontos de `scan`.
   - **`fit`**: para cada eficiência do sinal em `fit_efficiencies` (0.995 … 0.80, a fração do MC × `w_mc` que passa), o dado que passa o corte é ajustado de novo, com a forma do sinal do MC que passa o mesmo corte. S e B (combinatório + peakings) são os rendimentos do fit dentro da janela do passo 1. É o B de verdade sob o pico: no KPIK a sideband subestima esse B em ~4×. Os fits rodam em paralelo (`n_threads`).
3. O corte é o da FOM máxima, ou o de `channels.<CH>.cut`.

A varredura pela sideband (`scan`, 50 pontos) roda nos dois modos e dá a curva de eficiência sinal × sideband. O log avisa se o N efetivo do MC na janela for pequeno, porque aí a eficiência do sinal sai em degraus. Com `fom: fit`, o yaml guarda também `B0_fit` (o B na janela pelo fit sem corte), `fom_no_cut` e `scan_fit` (uma linha por fit).

Depois do corte:
- **fits de massa sem e com o corte**, com o mesmo procedimento (forma do sinal no MC sem peso que passa o corte), em cada bloco de run e com todos juntos;
- **Dalitz antes e depois do corte e a razão**: dado e MC sem peso nenhum, na janela |m − m_B| < `mass_window_mev` do `dalitz.yaml`. O dado vai no Dalitz normal e o MC no square Dalitz. A razão é ε_bin/ε_total, a eficiência do corte no bin dividida pela total: branco = 1 (o corte não esculpe o Dalitz), escala simétrica 1 ± z (z do percentil 95 dos desvios, dado e MC juntos). O título traz o χ²/ndf contra 1 e o ε_total. Bins da razão: `threshold.dalitz_ratio_bins` (25 × 25 no dado, 24 × 24 no SDP, 24 × 12 dobrado); os painéis antes/depois usam os bins do `dalitz.yaml`.
- **Só refazer plots, sem treinar nem refazer o threshold:** `python mva_pipeline.py --channel <CH> --replot features dalitz` (FEATURES_<CH> com o L4 e o w_mc de agora; DALITZ_MVA_* com o APPLY e o `cut_used` do `threshold_<CH>.yaml`).

Plots (`THRESHOLD/`):
- `FOM_PURITY_<CH>_XGB_PROB` e `EFFICIENCY_<CH>_XGB_PROB` (sinal × sideband, pela varredura);
- `SIG_VS_BKG_EFF_<CH>_XGB_PROB`: tipo curva ROC, a eficiência do sinal (MC, eixo y) × a do fundo (sideband, eixo x) varrendo o corte, com a estrela no corte escolhido; os dois valores no corte também vão para o yaml (`eff_at_cut`);
- `COMB_EFF_<CH>_XGB_PROB` (só com `fom: fit`): eficiência do corte no combinatório sob o pico (pelo fit) e na sideband, com a do sinal (MC) de referência;
- `mass_<before|after>_cut_<CH>[_<bloco>][_log].pdf`;
- `DALITZ_MVA_RATIO_<CH>.pdf` (dado e MC: sem corte | com corte | razão) e `DALITZ_MVA_RATIO_1D_<CH>.pdf` (a razão em 1D, dado e MC, com a eficiência total tracejada);
- `DALITZ_MVA_1D_<CH>.pdf`: as 4 variáveis do Dalitz em 1D antes e depois do corte, com a razão depois/antes embaixo (página 1: dado; página 2: MC).

O `hep_ml` precisa estar no ambiente do pipeline (`pip install --user hep_ml`).
