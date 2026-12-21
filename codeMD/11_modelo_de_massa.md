# 11. Modelo de massa (`fits/mass_model.yaml`, `fits/bmass.py`)

O sPlot, o threshold do MVA e o fit final usam **o mesmo** modelo de massa do B, num módulo só: `study_selections/FINAL/fits/bmass.py`. Ele usa numpy e iminuit, sem zfit, e trabalha em MeV.

O PID tight continua com o modelo dele, com zfit (`fits/fit_models.yaml`, `utils_selections/fits_pid.py`).

## Componentes

| componente | forma | o que flutua no dado |
|---|---|---|
| sinal | Gauss + CB (cauda à esquerda) + CB (cauda à direita), com média comum. A forma inteira vem do fit do MC de sinal | a média μ e **um** fator de largura (`scale`), comum às três larguras; no KKK (`float_tails`) também as caudas α₁ e α₂, partindo do MC, entre 0.25× e 4× (`tail_factor`) |
| combinatório | `exp2`: f·exp(`slope`·m) + (1 − f)·exp(`slope2`·m), ou uma exponencial só | as inclinações e a fração `f_comb` |
| peakings | CB + CB do MC de cada cross-feed: o MC do canal de origem reconstruído na hipótese deste canal | o rendimento; com `peak_float` (KPIPI, KPIK, PIPIPI), também a posição e a largura, comuns aos peakings do canal |

**Posição e largura dos peakings (`peak_float`).** A massa de um candidato com mis-ID depende do momento dos traços, e o espectro de momento do MC não é o do dado. Por isso o pico do cross-feed no dado sai deslocado e mais largo que no MC. É o que se via nos pulls do PIPIPI (Kππ → πππ) e do KPIK (Kππ → KπK). Com `peak_float`, o dado ajusta:
- `shift`: μ → μ + d (um peaking só, como no PIPIPI);
- `stretch`: μ → m_B + k (μ − m_B), que afasta ou aproxima do B os peakings dos dois lados do sinal ao mesmo tempo (KPIPI e KPIK);
- `scale`: as larguras × fator.

Os limites estão em `data_params` (`peak_shift`, `peak_stretch`, `peak_scale`). Num canal com `peak_float`, a cauda do sinal do lado do peaking fica fixa no MC: as duas soltas ao mesmo tempo são degeneradas (o peaking alargado come a cauda e o N_sig cai). O fit parte de três posições do peaking (deslocamento 0, −12 e +12 MeV, ou stretch 1, 1.25 e 0.8) e fica com o de menor NLL.

**Duas exponenciais ou uma:** o intervalo começa em 5150 MeV. Na borda de baixo pode subir o fundo parcialmente reconstruído (íngreme), e em massa alta sobra o combinatório (quase plano). Os intervalos de `slope` (íngreme, de −0.10 a −0.003 por MeV) e de `slope2` (plana, de −0.003 a +0.020 por MeV) não se sobrepõem, então as duas exponenciais não trocam de papel. O fit sempre ajusta as duas versões e fica com a `exp2` só se ela for válida e melhorar o −log L em mais de 3 (razão de verossimilhança para os 2 parâmetros a mais). Senão (degenerada, inválida ou sem ganho), fica uma exponencial só, com a inclinação livre no intervalo das duas (−0.10 a +0.020). Antes, a exponencial simples ficava presa em −0.003 e não conseguia ser plana. O log diz qual ficou, e o summary guarda `comb`.

**Chutes:** o fit roda a partir de dois chutes para o rendimento dos peakings (2% e 10% do total, `peak_start_fractions`), e fica o de menor NLL entre os válidos.

A forma de cada peaking sai do fit CB + CB no MC do cross-feed (`final`). O intervalo e o chute desse fit vêm de `configs/crossfeed/crossfeed.yaml`, bloco `fit`. Um peaking com rendimento menor que `min_peak_yield` sai do modelo, e o fit é refeito sem ele.

## Fits

- **Todas as cargas:** fit estendido. É binado, com 1000 bins (`fit_bins`, 0.4 MeV por bin), o que equivale ao não binado e é rápido.
- **Simultâneo B⁻/B⁺** (`bmass.fit_simultaneous`, usado pelo notebook do fit final):
  - a forma é a mesma nas duas cargas, menos os parâmetros de `per_charge`;
  - cada espécie tem N e A_raw, com N(B⁻) = N (1 + A)/2 e N(B⁺) = N (1 − A)/2;
  - o A_raw do sinal e o erro dele saem direto do Hesse.
- **Fit final:** simultâneo por bloco de run × carga (`FINAL_FIT/final_fit/catfit.py`, ver [08_fit_final.md](08_fit_final.md)). Usa o mesmo `Model`, com um modelo por bloco (a forma do sinal do MC do bloco).

## Config (`fits/mass_model.yaml`)

| chave | o que é |
|---|---|
| `range_mev` | intervalo do fit, 5150–5550 MeV; `channels.<CH>.range_mev` sobrescreve (PIPIPI começa em 5165) |
| `comb` | `exp2` (padrão) ou `exp`; `channels.<CH>.comb` sobrescreve |
| `channels.<CH>.peaks` | canais de origem dos peakings (precisam estar em `crossfeed.yaml` → `produce`) |
| `channels.<CH>.float_tails` | caudas do sinal livres no dado (`a1`, `a2`, `n1`, `n2`) |
| `channels.<CH>.peak_float` | posição e largura dos peakings livres no dado: `shift` ou `stretch`, e `scale` |
| `data_params` | chute e limites de `scale`, `slope`, `slope2`, `f_comb`, `peak_shift`, `peak_stretch` e `peak_scale`; quanto μ pode andar em torno do μ do MC (`mu_window`); o intervalo das caudas livres (`tail_factor`) |
| `signal_mc` | chute e limites do fit do MC de sinal |
| `fit_bins`, `plot_bins`, `min_peak_yield`, `peak_start_fractions` | bins do fit, bins dos plots e do χ², o rendimento mínimo de um peaking, os chutes dos peakings |

| canal | intervalo (MeV) | peakings | livre no dado além de μ e `scale` |
|---|---|---|---|
| KKK | 5150–5550 | Kππ → KKK | caudas α₁, α₂ |
| KPIPI | 5150–5550 | πππ → Kππ, KπK → Kππ | stretch e largura dos peakings |
| KPIK | 5150–5550 | KKK → KπK, Kππ → KπK | stretch e largura dos peakings |
| PIPIPI | 5165–5550 | Kππ → πππ | deslocamento e largura do peaking |

## Plots

`bmass.plot_result` desenha o fit de todas as cargas num painel. O fit simultâneo sai com **B⁻ e B⁺ lado a lado, colados e com o mesmo eixo y**, o que deixa ver a diferença de tamanho dos picos. Embaixo de cada painel vai o pull. O y já reserva espaço acima dos dados para a caixa de texto e para a legenda. Com `avoid_overlap` (o fit final usa), o teto do y sobe até a caixa e a legenda ficarem acima dos dados e da curva que estão embaixo delas. Na escala log, o piso do eixo é 5% do menor bin com dado, para não sobrarem décadas vazias.
