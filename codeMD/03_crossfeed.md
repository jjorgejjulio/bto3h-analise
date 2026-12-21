# 3. Cross-feed (mis-ID entre canais)

Um B verdadeiro de um canal, lido com a hipótese de massa de outro canal, forma um pico deslocado: π → K sobe a massa, K → π desce. Esses picos entram como componentes de forma fixa (peakings) nos fits de massa.

Código: `steps/step_crossfeed.py` → `utils_selections/crossfeed.py`. Config: `configs/crossfeed/crossfeed.yaml`.

## Amostras

O MC da origem é reconstruído como o destino: mesma ordenação, massa na hipótese do destino e seleção do destino. Há duas amostras:

| amostra | seleção | usada por |
|---|---|---|
| `study` | até o PID loose do destino | estudos de PID tight |
| `final` | seleção completa do destino (PID tight + PID update + veto) | sPlot, FOM do MVA e fit final |

As amostras ficam em `<data_root>/CROSSFEED/<study|final>/<SRC>_<DST>.root`.

## Fits

Cada amostra é ajustada com CB + CB, média comum: cauda à esquerda (α₁ > 0) e à direita (α₂ < 0). Intervalo e chute por par em `fit.pairs`, limites em `fit.bounds`.

Quais cross-feeds entram em cada canal (`use_in_fits`):

| destino | origens |
|---|---|
| KKK | KPIPI, KPIK |
| KPIPI | PIPIPI, KPIK |
| KPIK | KKK, KPIPI |
| PIPIPI | KPIPI (o KπK → πππ foi tirado de vez: não é produzido nem usado) |

O sPlot, a FOM do MVA e o fit final usam os peakings de `fits/mass_model.yaml` (chave `peaks`); o PID tight, os de `fits/fit_models.yaml`.

## Tabela de eficiência

Com `crossfeed: true` num canal, o pipeline produz as amostras `study` em que ele é o destino e grava uma tabela em `study_selections/FINAL/CROSSFEED_EFFICIENCY/` (ao lado das pastas `RESULTS_<CH>`):

| arquivo | conteúdo |
|---|---|
| `crossfeed_efficiency_study.pdf` | tabela: uma linha por par origem → destino, uma coluna por etapa do destino |
| `crossfeed_efficiency_study.yaml`, `.csv` | os mesmos números, mais as contagens |

Com `crossfeed_final: true`, sai a mesma tabela para a amostra `final` (`crossfeed_efficiency_final.*`), que inclui PID tight, PID update e veto do destino.

Junto com cada tabela saem as distribuições de massa do B (na hipótese do destino) de cada par, depois de todas as seleções do destino daquela amostra:

| arquivo | conteúdo |
|---|---|
| `crossfeed_mass_<study\|final>.pdf` | um painel por par origem → destino, com a massa nominal do B tracejada e N, média e RMS |
| `crossfeed_mass_<study\|final>.yaml` | o histograma de cada par (bordas e contagens, 80 bins), N, média, mediana e RMS |

A eficiência é cumulativa e relativa ao MC verdadeiro da origem: ε(etapa) = N(passa até a etapa do destino) / N(MC da origem com truth-matching). Avulso: `python steps/step_crossfeed.py table --kind study|final [--dst CH ...]`.
