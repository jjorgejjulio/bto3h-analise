# 9. Dalitz plots, plots por nível e tabela de eficiências

## Dalitz (`utils_selections/dalitz.py`, `configs/dalitz/dalitz.yaml`)

- **Massas:** são as massas de dois corpos **sem DTF**, `B_M12/13/23_<CH>`, na hipótese do canal. A janela é |m_B − 5279.34| < 40 MeV (`mass_window_mev`).
- **O que cada amostra mostra:** o dado mostra o Dalitz normal (m²_ij em GeV²). O MC mostra o square Dalitz (m′, θ′), pesado pelo jacobiano.
- **Simetrização por canal** (`channels`):

  | canal | `pair` (Dalitz normal) | eixos | `sq_pair` (square Dalitz) |
  |---|---|---|---|
  | KKK, PIPIPI | 1 e 2, idênticos | Dalitz dobrado: s_low × s_high | 1 e 2; θ′ dobrado em [0, 0.5] |
  | KPIPI | 2 e 3 (π± π∓, não idênticos) | m²(ππ) × m²(Kπ) | 2 e 3 (π⁺π⁻) |
  | KPIK | 1 e 3 (K± K∓, não idênticos) | m²(KK) × m²(Kπ) | 2 e 3 (π⁺K⁻) |
- **Square Dalitz:** m′ vem da massa do par (a, b) do `sq_pair`, e θ′ é o ângulo entre o terceiro traço e o a no referencial de repouso de (a, b). Nos canais não simétricos, o `sq_pair` é o par 23, em que o MC foi gerado plano no SDP. Na massa desse par, o MC tem a forma de U (picos nas duas bordas), que é a cara de m′ plano. Sem `sq_pair`, vale o `pair`.
- **Limites cinemáticos:** usam a massa do B do próprio candidato. Com as massas sem DTF, m_B varia dentro da janela, e limites com a massa nominal cortariam as bordas do Dalitz.
- **Faixas do veto do D0:** o veto D0→K⁺K⁻ do KKK (m(K⁺K⁻) entre ≈1842 e ≈1932 MeV, a janela uniforme mais a ponte, ver [05_veto_d0.md](05_veto_d0.md)) vale para os dois pares K⁺K⁻. No Dalitz dobrado, isso aparece como duas faixas vazias:
  - uma vertical, em s_low ≈ 3.39–3.74 GeV²;
  - uma horizontal e curta, em s_high na mesma faixa, logo acima da ponta de baixo (s_low = s_high ≈ 2.85 GeV²).

  As duas são esperadas e só aparecem do L4 em diante.
- **Eixos:** começam no 0 e vão até o limite cinemático com a maior massa do B da janela. Os números ficam a cada `tick_gev2` (5 GeV²), e os painéis são quadrados. No square Dalitz, os números ficam a cada 0.2 (θ′ dobrado: 0.1).
- **Bins:** `bins_norm` / `bins_norm_folded` no dado (200 × 200 em todos os canais, dobrado ou não) e `bins_sq` / `bins_sq_folded` no MC (50 × 50; dobrado 50 × 25, θ′ com a metade dos bins).
- **Trocou os bins?** O Dalitz dos níveis não gravados (HLT1, HLT2, loose, V_K) do final mass vem do `stage_dalitz_<CH>.yaml` da etapa `selection`. Para refazer só ele, sem refazer a seleção: `python steps/step_selection.py --channel <CH> --dalitz-only` (um loop nos ntuples, não grava L2 nem relatórios); depois `python steps/step7_final_mass_plots.py --config configs/final_mass/final_mass_<CH>.yaml`.

O mesmo código faz:
- os Dalitz por nível do `final_mass`;
- os Dalitz antes e depois do corte do MVA;
- os Dalitz por carga do fit final;
- a razão do Dalitz com/sem o corte do MVA (`dalitz.plot_cut_ratio`, no threshold): o dado no Dalitz normal e o MC no SDP, sem peso, com as variáveis calculadas dos momentos dos traços (`dalitz.momentum_variables`).

## Plots por nível (`steps/step7_final_mass_plots.py`, `configs/final_mass/final_mass_<CH>.yaml`)

Massa (linear e log), cutflow e Dalitz de cada nível (seleção, L2, L3, L4, MVA), lado a lado:
- `final_mass/mass/MASS_LEVELS_<CH>.pdf`;
- `final_mass/cutflow/CUTFLOW_<CH>.pdf`;
- `final_mass/dalitz/DALITZ_LEVELS_<CH>_ALL.pdf`.

## Resumo de eficiências (`steps/step6_final_summary.py`)

- **Por canal:** `RESULTS_<CH>/FINAL_SUMMARY/final_cuts_<CH>.yaml` (cada corte na ordem em que é aplicado, com o nome real das branches; produtos de ProbNN abertos traço a traço; `variables` lista as branches de um corte composto) e `final_efficiencies_<CH>.yaml` (a eficiência de cada corte e de cada etapa no dado e no MC até o último nível produzido).
- **Todos os canais:** `final_mass/efficiency/EFFICIENCY_TABLE_ALL_CHANNELS.pdf`, refeita a cada rodada. A primeira tabela mostra todos os canais corte a corte (eficiência / acumulada, com o total de cada etapa em destaque); depois vêm a tabela por etapa e as páginas de cada canal.

## Dalitz com o teste do quadrimomento (`notebook/dalitz_4momentum.ipynb`)

Só no notebook, fora do pipeline. Além da janela de massa (|m(B) − m_B| < 50 MeV), guarda só os candidatos em que a soma dos quadrimomentos dos três traços (`p<i>_PX/PY/PZ/ENERGY`) é igual ao quadrimomento do B (`B_PX/PY/PZ/ENERGY`), dentro da tolerância do notebook, e faz o Dalitz e o square Dalitz com eles. Serve para testar o Dalitz enquanto não há DTF certo para todos os canais.
