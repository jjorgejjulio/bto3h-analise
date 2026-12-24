# Fit de massa: resumo

Notebook `11_fit_massa_roofit.ipynb`, ROOT 6.32.16, SEED = 2026, 24 pontos iniciais por fit.

## Fontes

Dado e MC: tuples finais de cada canal (`fonte dos tuples`: `pipeline` = `<data_root>/<CH>/MVA/FINAL`, `snapshot` = `/courses/analises/Jorge_data/FINAL_NOTEBOOK`). Formas e eficiências dos misID: tuples e yaml do crossfeed (`counts.mc_truth_src` = N gerado). Eficiência do MVA: yaml do corte do MVA de cada canal. BR: dicionário `BR` definido na célula de configuração do notebook.

|  | fonte dos tuples | dado: arquivos | MC: arquivos | eficiência do MVA (MC) | yaml do MVA | N gerado (yaml do crossfeed) | BR (dicionário BR do notebook) |
|---|---|---|---|---|---|---|---|
| PIPIPI | pipeline | 2 | 5 | 0.9724 | /home/jovyan/WORK_JORGE/btohhh-run-3-analysis/Analysis/MVA/RESULTS_MVA/PIPIPI/FINAL/mva_cut_PIPIPI.yaml | 302283 | 1.52e-05 ± 1.4e-06 |
| KPIPI | pipeline | 2 | 4 | 0.9901 | /home/jovyan/WORK_JORGE/btohhh-run-3-analysis/Analysis/MVA/RESULTS_MVA/KPIPI/FINAL/mva_cut_KPIPI.yaml | 219014 | 5.1e-05 ± 2.9e-06 |
| KPIK | pipeline | 2 | 5 | 0.9650 | /home/jovyan/WORK_JORGE/btohhh-run-3-analysis/Analysis/MVA/RESULTS_MVA/KPIK/FINAL/mva_cut_KPIK.yaml | 332206 | 5e-06 ± 7e-07 |
| KKK | pipeline | 2 | 5 | 0.9969 | /home/jovyan/WORK_JORGE/btohhh-run-3-analysis/Analysis/MVA/RESULTS_MVA/KKK/FINAL/mva_cut_KKK.yaml | 347391 | 3.37e-05 ± 2.2e-06 |

## Configuração dos fits

|  | janela [MeV/c2] | peakings | forma livre (delta, k) |
|---|---|---|---|
| KKK | 5165-5400 | KPIPI | KPIPI |
| PIPIPI | 5200-5400 | KPIPI | - |
| KPIK | 5200-5400 | KKK, KPIPI | - |
| KPIPI | 5200-5400 | PIPIPI, KPIK | PIPIPI |

## Validade

Todos os fits de MC, total e por carga são válidos (status 0, covQual 3, melhor mínimo reencontrado por pelo menos 3 pontos iniciais e nenhum ponto inicial abaixo dele).

Fit total e fit por carga são válidos nos mesmos canais.

## Resultados

### Fit aos dados

|  | KKK | PIPIPI | KPIK | KPIPI |
|---|---|---|---|---|
| mu | 5279.727 ± 0.020 | 5278.983 ± 0.049 | 5279.369 ± 0.100 | 5279.499 ± 0.026 |
| sigma | 16.477 ± 0.058 | 16.36 ± 0.21 | 16.286 ± 0.092 | 15.81 ± 0.13 |
| sigma_G | 18.125 ± 0.072 | 23.00 ± 0.42 | 81 ± 61 | 26.04 ± 0.40 |
| rG | 1.1000 ± 0.0020 | 1.405 ± 0.018 | 5.0 ± 3.7 | 1.647 ± 0.016 |
| aL | 1.104 ± 0.029 | 1.388 ± 0.029 | 2.74 ± 0.16 | 3.05 ± 0.10 |
| nL | 4.62 (C) | 3.543 (C) | 2.658 (C) | 2.779 (C) |
| aR | 1.116 ± 0.026 | 3.14 ± 0.27 | 2.61 ± 0.14 | 3.7 ± 1.5 |
| nR | 4.596 (C) | 3.69 (C) | 2.858 (C) | 2.795 (C) |
| fG | 0.492 ± 0.014 | 0.400 ± 0.035 | 0.0072 ± 0.0013 | 0.475 ± 0.018 |
| f_CB | 0.508 ± 0.014 | 0.600 ± 0.035 | 0.9928 ± 0.0013 | 0.525 ± 0.018 |
| s_eff | 17.308 ± 0.047 | 19.292 ± 0.078 | 17.6 ± 1.9 | 21.29 ± 0.12 |
| A_raw | -0.0534 ± 0.0010 | +0.1149 ± 0.0030 | -0.1670 ± 0.0044 | +0.0090 ± 0.0009 |
| N_sig | 1,953,776 ± 6,777 | 345,948 ± 1,200 | 148,467 ± 849 | 2,239,435 ± 7,770 |
| b | -0.00801 ± 0.00058 | -0.00467 ± 0.00017 | -0.01216 ± 0.00012 | -0.00852 ± 0.00010 |
| A_raw_comb | 0.0045 ± 0.0085 | 0.020 ± 0.012 | -0.0315 ± 0.0044 | -0.0046 ± 0.0032 |
| N_comb | 217,031 ± 10,171 | 83,431 ± 1,311 | 164,417 ± 1,492 | 567,783 ± 5,106 |
| chi2/ndf | 109.1/66 = 1.65 | 71.3/56 = 1.27 | 72.3/55 = 1.31 | 51.5/53 = 0.97 |

### Massa e largura

|  | mu MC [MeV/c2] | mu dados [MeV/c2] | mu dados - MC [MeV/c2] | s_eff MC [MeV/c2] | s_eff dados [MeV/c2] | s_eff dados / MC |
|---|---|---|---|---|---|---|
| KKK | 5279.207 ± 0.044 | 5279.727 ± 0.020 | 0.520 ± 0.049 | 15.15 ± 0.17 | 17.308 ± 0.047 | 1.143 ± 0.013 |
| PIPIPI | 5278.594 ± 0.053 | 5278.983 ± 0.049 | 0.389 ± 0.072 | 15.895 ± 0.088 | 19.292 ± 0.078 | 1.2137 ± 0.0083 |
| KPIK | 5278.970 ± 0.041 | 5279.369 ± 0.100 | 0.40 ± 0.11 | 15.652 ± 0.074 | 17.6 ± 1.9 | 1.13 ± 0.12 |
| KPIPI | 5278.998 ± 0.050 | 5279.499 ± 0.026 | 0.501 ± 0.057 | 16.487 ± 0.090 | 21.29 ± 0.12 | 1.2916 ± 0.0100 |

### Rendimentos

| canal | componente | B- | B+ | total (fit total) | A_raw |
|---|---|---|---|---|---|
| KKK | N_sig | 924,672 ± 1,383 | 1,029,083 ± 1,429 | 1,953,776 ± 6,777 | -0.0534 ± 0.0010 |
| KKK | N_S | 1,050,955 ± 1,572 | 1,171,374 ± 1,626 | 2,222,428 ± 7,709 | - |
| KKK | N_comb | 109,059 ± 1,289 | 108,076 ± 1,308 | 217,031 ± 10,171 | - |
| KKK | N_KPIPI | 16,256 (C) | 15,873 (C) | 32,129 ± 3,183 | - |
| PIPIPI | N_sig | 192,876 ± 767 | 153,119 ± 701 | 345,948 ± 1,200 | +0.1149 ± 0.0030 |
| PIPIPI | N_S | 215,123 ± 856 | 172,174 ± 788 | 387,261 ± 1,343 | - |
| PIPIPI | N_comb | 42,511 ± 748 | 40,882 ± 697 | 83,431 ± 1,311 | - |
| PIPIPI | N_KPIPI | 3,986 (C) | 3,892 (C) | 7,878 ± 869 | - |
| KPIK | N_sig | 61,854 ± 438 | 86,653 ± 482 | 148,467 ± 849 | -0.1670 ± 0.0044 |
| KPIK | N_S | 64,912 ± 459 | 90,741 ± 504 | 155,612 ± 890 | - |
| KPIK | N_comb | 79,591 ± 502 | 84,775 ± 524 | 164,417 ± 1,492 | - |
| KPIK | N_KKK | 6,471 (C) | 7,206 (C) | 13,676 ± 1,149 | - |
| KPIK | N_KPIPI | 30,938 (C) | 30,208 (C) | 61,146 ± 1,011 | - |
| KPIPI | N_sig | 1,129,704 ± 1,360 | 1,109,497 ± 1,518 | 2,239,435 ± 7,770 | +0.0090 ± 0.0009 |
| KPIPI | N_S | 1,267,757 ± 1,527 | 1,243,031 ± 1,700 | 2,511,325 ± 8,713 | - |
| KPIPI | N_comb | 282,831 ± 1,157 | 285,440 ± 1,386 | 567,783 ± 5,106 | - |
| KPIPI | N_PIPIPI | 83,769 (C) | 66,494 (C) | 150,264 ± 11,055 | - |
| KPIPI | N_KPIK | 10,910 (C) | 15,268 (C) | 26,177 ± 3,589 | - |

### Fit total × fit por carga

| canal | grandeza | fit total | fit por carga (B- + B+) | diferenca | diferenca / sigma |
|---|---|---|---|---|---|
| KKK | N_sig | 1,953,776 ± 6,777 | 1,953,755 ± 1,989 | -21 | -0.00 |
| KKK | N_comb | 217,031 ± 10,171 | 217,135 ± 1,836 | 104 | +0.01 |
| KKK | mu | 5279.727 ± 0.020 | 5279.726 ± 0.015 | -0.001 | -0.05 |
| KKK | s_eff | 17.308 ± 0.047 | 17.309 ± 0.019 | 0.001 | +0.03 |
| PIPIPI | N_sig | 345,948 ± 1,200 | 345,995 ± 1,039 | 47 | +0.03 |
| PIPIPI | N_comb | 83,431 ± 1,311 | 83,393 ± 1,022 | -38 | -0.02 |
| PIPIPI | mu | 5278.983 ± 0.049 | 5278.984 ± 0.039 | 0.001 | +0.01 |
| PIPIPI | s_eff | 19.292 ± 0.078 | 19.285 ± 0.042 | -0.007 | -0.08 |
| KPIK | N_sig | 148,467 ± 849 | 148,507 ± 651 | 40 | +0.04 |
| KPIK | N_comb | 164,417 ± 1,492 | 164,366 ± 726 | -51 | -0.03 |
| KPIK | mu | 5279.369 ± 0.100 | 5279.385 ± 0.076 | 0.017 | +0.13 |
| KPIK | s_eff | 17.6 ± 1.9 | 17.66 ± 0.18 | 0.0 | +0.01 |
| KPIPI | N_sig | 2,239,435 ± 7,770 | 2,239,200 ± 2,038 | -235 | -0.03 |
| KPIPI | N_comb | 567,783 ± 5,106 | 568,271 ± 1,806 | 488 | +0.09 |
| KPIPI | mu | 5279.499 ± 0.026 | 5279.500 ± 0.016 | 0.002 | +0.05 |
| KPIPI | s_eff | 21.29 ± 0.12 | 21.315 ± 0.028 | 0.02 | +0.17 |

Diferenças acima de 1 sigma:

nenhuma

### Qualidade

| fit | canal | status | covQual | EDM | -lnL | chi2/ndf | parametros livres | no limite | inicios no minimo | valido |
|---|---|---|---|---|---|---|---|---|---|---|
| MC de sinal | PIPIPI | 0 | 3 | 2.2e-04 | 637015.64 | 1.11 | 8 | - | 18/24 | sim |
| MC de sinal | KPIPI | 0 | 3 | 2.4e-04 | 696573.88 | 1.23 | 8 | - | 14/24 | sim |
| MC de sinal | KPIK | 0 | 3 | 1.3e-04 | 812968.91 | 0.95 | 8 | - | 17/24 | sim |
| MC de sinal | KKK | 0 | 3 | 7.1e-04 | 1183182.70 | 1.21 | 8 | - | 10/24 | sim |
| MC de misID | KPIPI -> PIPIPI | 0 | 3 | 4.7e-06 | 10340.58 | 1.79 | 6 | nL | 16/24 | sim |
| MC de misID | PIPIPI -> KPIPI | 0 | 3 | 2.2e-06 | 237037.56 | 2.01 | 6 | - | 23/24 | sim |
| MC de misID | KPIK -> KPIPI | 0 | 3 | 9.5e-07 | 160247.31 | 2.03 | 6 | - | 24/24 | sim |
| MC de misID | KKK -> KPIPI | 0 | 3 | 1.2e-05 | 51874.99 | 0.93 | 6 | - | 24/24 | sim |
| MC de misID | KKK -> KPIK | 0 | 3 | 4.8e-06 | 36528.88 | 1.48 | 6 | nL | 21/24 | sim |
| MC de misID | KPIPI -> KPIK | 0 | 3 | 2.3e-06 | 23414.65 | 1.55 | 6 | - | 24/24 | sim |
| MC de misID | KPIPI -> KKK | 0 | 3 | 6.7e-06 | 25461.50 | 1.22 | 6 | - | 23/24 | sim |
| MC de sinal, por carga | PIPIPI B- | 0 | 3 | 3.4e-04 | 318886.17 | 1.61 | 8 | - | 10/24 | sim |
| MC de sinal, por carga | PIPIPI B+ | 0 | 3 | 5.8e-05 | 318126.71 | 1.12 | 8 | - | 11/24 | sim |
| MC de sinal, por carga | KPIPI B- | 0 | 3 | 2.2e-04 | 345670.80 | 1.06 | 8 | - | 13/24 | sim |
| MC de sinal, por carga | KPIPI B+ | 0 | 3 | 6.3e-05 | 350899.11 | 1.10 | 8 | - | 18/24 | sim |
| MC de sinal, por carga | KPIK B- | 0 | 3 | 6.7e-05 | 406161.72 | 0.90 | 8 | - | 22/24 | sim |
| MC de sinal, por carga | KPIK B+ | 0 | 3 | 6.3e-05 | 406803.04 | 1.34 | 8 | - | 17/24 | sim |
| MC de sinal, por carga | KKK B- | 0 | 3 | 1.9e-04 | 589759.18 | 1.20 | 8 | - | 17/24 | sim |
| MC de sinal, por carga | KKK B+ | 0 | 3 | 2.4e-04 | 593416.29 | 1.10 | 8 | - | 14/24 | sim |
| dados, total | PIPIPI | 0 | 3 | 5.9e-06 | -81.43 | 1.27 | 10 | - | 5/24 | sim |
| dados, total | KPIPI | 0 | 3 | 8.8e-05 | -684.62 | 0.97 | 13 | - | 6/24 | sim |
| dados, total | KPIK | 0 | 3 | 9.9e-05 | -6.12 | 1.31 | 11 | rG | 15/24 | sim |
| dados, total | KKK | 0 | 3 | 8.7e-08 | 789.80 | 1.65 | 12 | rG | 14/24 | sim |
| dados, por carga | PIPIPI B- | 0 | 3 | 4.5e-07 | -19.22 | 1.06 | 6 | - | 24/24 | sim |
| dados, por carga | PIPIPI B+ | 0 | 3 | 6.7e-06 | -6.38 | 1.35 | 6 | - | 23/24 | sim |
| dados, por carga | KPIPI B- | 0 | 3 | 1.6e-09 | -319.33 | 1.35 | 6 | - | 24/24 | sim |
| dados, por carga | KPIPI B+ | 0 | 3 | 3.4e-08 | -283.70 | 1.60 | 6 | - | 24/24 | sim |
| dados, por carga | KPIK B- | 0 | 3 | 1.2e-06 | 36.11 | 1.12 | 6 | - | 24/24 | sim |
| dados, por carga | KPIK B+ | 0 | 3 | 5.6e-07 | 20.15 | 1.15 | 6 | - | 24/24 | sim |
| dados, por carga | KKK B- | 0 | 3 | 6.3e-07 | 507.39 | 1.70 | 6 | - | 23/24 | sim |
| dados, por carga | KKK B+ | 0 | 3 | 5.9e-09 | 378.19 | 1.78 | 6 | - | 24/24 | sim |

## Arquivos

Figuras: CARGAS_DADOS_KKK.pdf, CARGAS_DADOS_KPIK.pdf, CARGAS_DADOS_KPIPI.pdf, CARGAS_DADOS_PIPIPI.pdf, CARGAS_MC_KKK.pdf, CARGAS_MC_KPIK.pdf, CARGAS_MC_KPIPI.pdf, CARGAS_MC_PIPIPI.pdf, FIT_DADOS_LINEAR.pdf, FIT_DADOS_LOG.pdf, FIT_MC_LINEAR.pdf, FIT_MC_LOG.pdf, PEAKING_KKK.pdf, PEAKING_KPIK.pdf, PEAKING_KPIPI.pdf, PEAKING_PIPIPI.pdf

Tabelas (CSV e .tex): tab_mc_params, tab_data_params, tab_data_params_completa, tab_yields, tab_mass_width, tab_peaking, tab_reflexoes, tab_regiao_sinal, tab_qualidade, tab_total_vs_sim

Logs (fora de `fit_massa/`): `fit_massa_logs/LOG_FITS.txt`, `fit_massa_logs/LOG_MINUIT.txt`.
