# sPlot figures and validation of the signal MC correction

Written by `study_selections/FINAL/notebook/10_validacao_metodo.ipynb` (this folder is its output folder: `/home/jovyan/WORK_JORGE/btohhh-run-3-analysis/Analysis/study_selections/FINAL/notebook/validacao_metodo`).

Nothing is refitted or retrained; the notebook uses what the pipeline sPlot already produced.

1. **sPlot figures.** For each campaign (run block), the mass fit is redrawn from the stored result, and the sWeights of every species are shown.
2. **Validation of the production MC weights** (`w_nlt`, `w_mc`). The internal folds of the production reweighter (`mccorr.kfold_blocks`) are redone exactly. Each MC candidate, weighted by the model that never saw it, is compared with data that model never saw (test sample), and with the data it was trained on (fit sample, control): $\chi^2$/ndf, KS distance $D_{\rm KS}$, AUC/ROC of a data/MC classifier.

## Outputs

| file | content |
|---|---|
| `splot_fit_<CH>_<campaign>.pdf`, `splot_fit_<CH>_todas.pdf` | mass fit per campaign, and all campaigns in a 2x3 grid |
| `splot_sweights_<CH>.pdf` | sWeight of each species vs $B$ mass, one panel per campaign |
| `val_features_<CH>.pdf` | 11 MVA features, test sample: data vs MC uncorrected / $w_{nLT}$ / final, with pulls |
| `val_ROC_todos.pdf` | ROC of the data/MC classifier on the test sample, 4 channels |
| `tab_validacao.csv`, `tab_validacao.tex` | AUC (fit, test; uncorrected, corrected) and median $D_{\rm KS}$ per channel |
| `splot_fits.csv`, `ks_features.csv`, `auc_folds.csv`, `resumo.txt` | fit yields and $\chi^2$, every KS/$\chi^2$ value, AUC per fold, summary |

The `.tex` table needs `\usepackage{booktabs,graphicx}`.

## Run time (32 cores, FAST = False)

- KKK: 1.4 min
- PIPIPI: 1.2 min
- KPIK: 1.2 min
- KPIPI: 1.4 min
- whole notebook: 5.8 min
