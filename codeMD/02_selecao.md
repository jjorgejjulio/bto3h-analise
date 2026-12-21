# 2. Seleção → L2

Código: `steps/step_selection.py` → `utils_selections/selection_chain.py`. A selection roda numa passada só do RDataFrame, com as etapas na ordem de `selection.stages` (`configs/paths.yaml`).

| etapa | cortes | o que faz |
|---|---|---|
| HLT1 | `configs/hlt1/cuts_hlt1.yaml` | primeiro o B TOS do `Hlt1TrackMVA` ou do `Hlt1TwoTrackMVA` (sem TIS), depois `Hlt1TrackMVADecision` ou `Hlt1TwoTrackMVADecision` |
| HLT2 | `configs/hlt2/cuts_hlt2.yaml` | primeiro o B TOS do `Hlt2Topo2Body` ou do `Hlt2Topo3Body` (sem TIS), depois `Hlt2Topo2BodyDecision` ou `Hlt2Topo3BodyDecision` |
| loose_sel | `configs/loose_sel/cuts_loose_sel.yaml` | ghost probability < 0.5 e IsMuon = 0 nos 3 traços |
| vertex_kinematics | `configs/vk/cuts_vk.yaml` | topologia (χ² do vértice, MAXDOCA, DIRA) e cinemática (pT do B, ΣpT, Σp, pT dos traços, massa corrigida 4500 < `B_MCORR_OWNPV` < 6500 MeV) |
| pid_loose | `configs/pid_loose/cuts_<CH>.yaml` | PID loose por traço (ProbNN), específico de cada canal |

Os valores de cada corte estão nos YAMLs. Cada variável tem uma lista `cuts` de `[expressão, true/false, RÓTULO]`. **Só o primeiro corte com rótulo `RUN3` é aplicado**; sem rótulo, `true` conta como `RUN3`. As linhas `RUN2` e `Test` aparecem só nos plots, para comparação.

## O que sai

- **Arquivos do L2:** `<data_root>/<CH>/PID_LOOSE/l2_{data,mc}_<CH>__<amostra>.root`. As etapas intermediárias não são gravadas (`save_stage_datasets: false`).
- **Resumo da seleção:** `RESULTS_<CH>/base_sel/selection_summary_<CH>.yaml`, com o cutflow e a eficiência de cada etapa no dado e no MC.
- **Cortes com o nome real:** cada `eff_<CH>_<etapa>.yaml` grava, junto do corte, o campo `expression`: o corte como foi aplicado, com as branches da ntupla (uma variável derivada com `expr`, como `VETO_HLT1_OR`, aparece como a própria expressão: `Hlt1TrackMVADecision == 1 || Hlt1TwoTrackMVADecision == 1`).
- **Plots das etapas não gravadas:** a massa e o Dalitz dessas etapas saem como histogramas preenchidos na mesma passada (`stage_mass_<CH>.yaml`, `stage_dalitz_<CH>.yaml`).

## Detalhes

- Em KPIPI e KPIK, p1 é sempre o K e p2 o π de mesmo sinal, na ordem da tupla.
- A massa do B e as massas de dois corpos são calculadas na hipótese do canal (`kinematics.define_channel_kinematics`).
- O canal de controle e o nível de cada canal estão em `configs/base_sel/base_sel_<CH>.yaml`.
