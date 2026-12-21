# Análise B± → h±h±h∓ (Run 3, 2025): passo a passo

> A versão atual e completa está em [../ANALISE_PASSO_A_PASSO.md](../ANALISE_PASSO_A_PASSO.md). Estes arquivos são anteriores e têm partes desatualizadas (variáveis do MVA, regra do veto, parâmetros).

Esta pasta explica a análise inteira, etapa por etapa: de onde vêm os dados, cada corte da seleção, o PID, o veto do charm, o sPlot, o MVA e o fit final. Os arquivos estão na ordem em que as etapas rodam.

| arquivo | etapa |
|---|---|
| [01_dados.md](01_dados.md) | dados e MC de entrada, skim do Analysis Productions, nomes das branches |
| [02_selecao.md](02_selecao.md) | seleção (HLT1, HLT2, loose, vértice e cinemática, PID loose) → L2 |
| [03_crossfeed.md](03_crossfeed.md) | amostras de cross-feed (mis-ID entre canais) e os fits delas |
| [04_pid_tight.md](04_pid_tight.md) | PID tight e PID update → L3 |
| [05_veto_d0.md](05_veto_d0.md) | veto do D0 → L4 |
| [06_splot.md](06_splot.md) | sPlot: fit de massa com os peakings e sWeights |
| [07_mva.md](07_mva.md) | BDT, escolha do corte (FOM) → L5 |
| [08_fit_final.md](08_fit_final.md) | fit final por carga e A_raw |
| [09_dalitz_e_plots.md](09_dalitz_e_plots.md) | Dalitz plots, plots de massa por nível, tabela de eficiências |
| [10_MVA_splot_IMPORT.md](10_MVA_splot_IMPORT.md) | cópia independente do sPlot + MVA, para outro pipeline |
| [11_modelo_de_massa.md](11_modelo_de_massa.md) | modelo de massa (`fits/mass_model.yaml`, `fits/bmass.py`) do sPlot, do MVA e do fit final |

## Estrutura do código

```
Analysis/
  ap_skim/                 skim dos dados e MC do Analysis Productions (condor, lxplus)
  study_selections/FINAL/  pipeline principal: seleção, PID, veto, cross-feed, sPlot, plots
    Snakefile              orquestra tudo (e chama o MVA e o fit final)
    configs/               todos os cortes, janelas, modelos e caminhos (YAML)
    steps/                 um script por etapa (chamados pelo Snakefile)
    utils_selections/      funções usadas pelas etapas
    fits/                  modelo de massa (bmass.py + mass_model.yaml; fit_models.yaml = PID tight)
    notebook/              estudos que justificam escolhas (veto, sPlot, MVA); splot_mva.ipynb (a receita sem o PID,
                           um canal por vez: fit e sWeights por bloco de run, dado x MC com pulls, w_nLT,
                           GBReweighter do MVA e da aceitância com fechamento por AUC, BDT, FOM do PID tight e razão
                           do Dalitz com/sem corte) e final_fit.ipynb (fit final e opções do simultâneo)
    tools/                 inspeção das ntuplas e conversão RNTuple -> TTree
  MVA/                     BDT: treino, aplicação, FOM, corte (config: mva.yaml)
  FINAL_FIT/               fit final de massa por carga (config: final_fit.yaml)
  MVA_splot_IMPORT/        sPlot + MVA autocontidos, controlados por um YAML
  limpar_resultados.sh     apaga tudo o que o pipeline gerou (para rodar do zero)
```

## Níveis dos dados

Cada nível é gravado como um arquivo ROOT por amostra (período/polaridade no dado, semana no MC), em `<data_root>/<CH>/<ETAPA>/` (`output.data_root` do `configs/paths.yaml`, padrão `/courses/analises/Jorge_data`, ou `$BTOHHH_OUTPUT_DIR`).

| nível | conteúdo | pasta |
|---|---|---|
| L2 | seleção + PID loose | `PID_LOOSE/l2_*` |
| L3 | L2 + PID tight + PID update | `PID_TIGHT/l3_*` |
| L4 | L3 + veto do D0 (canais hhh) | `VETO/l4_*` |
| L5 | L4 + score do BDT (e, com corte, a amostra final) | `MVA/APPLY/l5_*`, `MVA/FINAL/l5_*_mvacut` |

Plots e YAMLs de resultado ficam em `study_selections/FINAL/RESULTS_<CH>/`, `MVA/RESULTS_MVA/<CH>/` e `FINAL_FIT/RESULTS_FINAL_FIT/<CH>/`.

## Como rodar

```bash
cd Analysis/study_selections/FINAL
bash run_pipeline.sh -n   # mostra as etapas que vão rodar (= as true), sem rodar
bash run_pipeline.sh      # roda TODAS as etapas true, em background (log em run_all.log)
bash run_pipeline.sh 8    # idem, com 8 jobs
```

Cada canal tem uma flag por etapa em `configs/paths.yaml` (`active_channels`): `selection`, `crossfeed`, `pid_tight`, `pid_update`, `veto`, `crossfeed_final`, `splot`, `mva`, `final_fit`, `final_mass`.

**Roda exatamente o que está `true`, e nada mais.** Uma etapa `false` não tem regra no Snakefile. O que ela produziria é só arquivo de entrada e tem que estar no disco; se faltar, o Snakemake para e diz qual arquivo falta, mas nunca refaz uma etapa `false` por conta própria. O `run_pipeline.sh` roda com `--forceall`, então toda etapa `true` roda, mesmo que já esteja em dia.

O MVA e o fit final têm configs próprias (`MVA/mva.yaml`, `FINAL_FIT/final_fit.yaml`) e recebem o mesmo `paths.yaml` pela variável `BTOHHH_PATHS_CONFIG`.

Para recomeçar do zero: `bash Analysis/limpar_resultados.sh --listar` mostra o que seria apagado; sem `--listar`, ele apaga depois de pedir confirmação.

## Canais

| canal | decaimento | árvore |
|---|---|---|
| KKK | B± → K± K± K∓ | hhh |
| KPIPI | B± → K± π± π∓ | hhh |
| KPIK | B± → K± π± K∓ | hhh |
| PIPIPI | B± → π± π± π∓ | hhh |
| PPK, PPPI | B± → p p̄ h± | pph (desligados) |

Nas ntuplas, os traços 1 e 2 têm a carga do B e o 3 a carga oposta. Todas as massas estão em MeV.
