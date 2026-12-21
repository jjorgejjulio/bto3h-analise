# 5. Veto do D0 → L4

Decaimentos B → D⁰ h com D⁰ → hh' aparecem como picos nas massas de dois corpos. Eles aparecem na hipótese do canal (o D⁰ "verdadeiro", por exemplo `B_M13_KKK` = m(K⁺K⁻)) e nas hipóteses com um traço mal identificado (o D⁰ com misID, por exemplo `B_M13_KKK_KKPI` = m(K⁺π⁻)). O veto tira os candidatos dentro de uma janela em torno do D⁰ em cada uma dessas variáveis.

Código: `steps/step5_charm_veto_study.py` (fits em `utils_selections/fits_veto.py`, janelas em `utils_selections/veto_config.py`). Config: `configs/veto/veto_<CH>.yaml` (variáveis e fits) e `configs/veto/veto_windows.yaml` (n_sigma, centro e sobreposição).

## O que o pipeline faz

| regra | faz |
|---|---|
| `veto_<CH>` | fita o pico do D⁰ em cada variável no L3 → `RESULTS_<CH>/VETO/fit_results_<CH>.yaml` e `D0_Vetos_<CH>.pdf`; monta a janela de cada variável → `veto_effective_<CH>.yaml` + o registro `SELECTION/effective_veto_<CH>.yaml` |
| `veto_apply_<CH>` | aplica o registro no L3 → `<data_root>/<CH>/VETO/l4_*` |
| `d0_veto_plots_<CH>` | massas antes/depois, `veto_check_<CH>.yaml` (eficiências; aplicado × Run 2) e `D0_veto_dalitz_<CH>_m13/m23.pdf` |

**Janela de cada variável** = centro ± `n_sigma` × σ_eff do fit **dela** (`n_sigma: 3`, centro = m_D0 do PDG, 1864.84 MeV; `center: fit` usa o μ do fit). O candidato passa se ficar fora de **todas** as janelas. Uma variável sem fit usa o σ médio da sua classe no canal, e isso fica marcado no `veto_effective`.

**Veto em uso:** o `override` do `veto_windows.yaml` tem o veto **original** (uniforme ± 3σ̄_eff + ponte até a borda cinemática do misID + 1σ̄ do misID; os mesmos cortes `abs(μ − m) > w` de `configs/veto/override/veto_override_<CH>.yaml` do commit a69bfa37): true KK [1842.0530, 1932.9372], true ππ/Kπ [1794.8019, 1885.5591], misID [1836.9195, 1890.4037] MeV. As janelas saem com 4 casas (`veto_uniform.ROUND_MEV`), então o corte é idêntico ao antigo.

**Sobrepor uma janela.** Em `configs/veto/veto_windows.yaml`, `override.<CH>.<variável>: [lo, hi]` vale no lugar da janela do fit, só para aquela variável. As outras continuam com o fit. O valor sobreposto vai para o L4, o `veto_effective`, o `final_cuts` e as tabelas de eficiência. Com `override` vazio, o pipeline segue só com os fits.

**Fits:**
- Num par `[v1, v2]` de `variable_pairs`, a simetrização (m13 ↔ m23 sorteado por evento) só é feita quando v2 é o espelho de v1 pela troca p1 ↔ p2 de partículas idênticas (KKK, PIPIPI). Os outros pares são fitados sem simetrizar.
- No KKK, o D⁰ → Kπ duplamente suprimido (m13(K→π, K)/m23(K→π, K)) usa gaussiana simples com σ entre 4 e 14 MeV.

## Estudo do veto uniforme e da strip: `notebook/D0_veto_study.ipynb`

O notebook **não refaz fits**: lê os `fit_results` e o L3 (dado e MC) e compara quatro regras:
- **pipeline:** o que foi aplicado no L4.
- **Run 2:** ±30 / ±60 MeV.
- **uniforme:** m_D0 ± w, com w = média dos 3σ_eff da classe nos 4 canais.
- **uniforme + fecho:** a uniforme com o fecho da strip.

A strip só aparece nos pares em que **os dois traços** têm veto misID: KKK m13/m23, KπK m13 e πππ m13/m23. Nesses pares, eventos com p₁ ≈ p₂ escapam das duas variáveis misID até m² = m²(borda misID) + 2(m_K² − m_π²). O fecho funciona assim:
- estende a janela true em uma largura do lado da reflexão;
- leva a borda do misID até √(E² − 2(m_K² − m_π²)), onde E é o fim da janela true, para o veto misID cobrir tudo a partir dali.

O notebook mostra:
- as larguras dos fits;
- quais pares podem ter strip;
- as janelas de cada regra;
- as eficiências no MC e na sideband;
- o Dalitz em volta do D⁰ com uma coluna por regra;
- a contagem de eventos na fatia.

No fim, imprime o bloco `override` da regra escolhida (`CHOICE`), pronto para colar no `veto_windows.yaml`.

## Saídas

- **L4:** `<data_root>/<CH>/VETO/l4_*`.
- **Veto aplicado:** `RESULTS_<CH>/VETO/veto_effective_<CH>.yaml`, com a janela, a fonte (`fit`, `override` ou σ médio) e o σ_eff de cada variável, e as janelas puras do fit em `fit_windows`.
- **Checagem:**
  - `veto_check_<CH>.yaml`: eficiências no MC, na sideband e no dado, do veto aplicado e do Run 2, e conferência com o L4;
  - `D0_veto_dalitz_<CH>_m13.pdf` e `_m23.pdf`: zoom no Dalitz antes do veto, com o Run 2 e com o veto aplicado.
- **Plots exploratórios:** `D0_veto_distributions_<CH>_before_after.pdf` e `D0_mass_all_hypotheses_<CH>.pdf`.
