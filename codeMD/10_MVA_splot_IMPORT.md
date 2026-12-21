# 10. MVA_splot_IMPORT: sPlot + MVA autocontidos

`Analysis/MVA_splot_IMPORT` faz, sozinho, o sPlot, a correção do MC de sinal, o BDT, a escolha do corte e a gravação dos `.root` finais. O MVA é o mesmo do `Analysis/MVA`:
- uGB com a eficiência do sinal plana no square Dalitz;
- as mesmas 9 variáveis;
- k-fold pelo número do evento;
- FOM pela sideband;
- os mesmos plots do threshold.

Ele não importa nada do resto do repositório, e **tudo** sai do `config.yaml`:
- os arquivos de entrada;
- os nomes das branches;
- o intervalo do fit e a sideband;
- o modelo de massa e os cross-feeds;
- as variáveis do BDT;
- as etapas ligadas;
- as pastas e os nomes das saídas.

Ele foi feito para entrar no Snakemake de outro pipeline sem misturar nada: as regras e as variáveis do Snakefile começam com `mvasplot_` / `MVASPLOT_`.

Dois configs:
- `config.yaml`: a cadeia inteira (sPlot → treino → aplicação → threshold → `.root`);
- `config_apply.yaml`: só aplica um modelo pronto (aplicação → threshold → `.root`), sem sPlot e sem treino. Ele herda o resto do `config.yaml` com `base: config.yaml`. Veja [Mandar o modelo para outra pessoa](#mandar-o-modelo-para-outra-pessoa).

## O que cada etapa faz

| etapa | lê | faz | grava |
|---|---|---|---|
| `splot` | dado, MC de sinal, MC dos cross-feeds | por bloco de run: fit de massa do dado (sinal + combinatório + cross-feeds) e sWeights; depois a correção do MC de sinal com o dado sWeighted (w_nLT por bloco e GBReweighter no Dalitz e na cinemática + vértice) | `<dir>/<CH>/splot/`: `sweights_<arquivo>.root` (`sw_<espécie>`, `block`), `mc_weights_<arquivo>.root` (`w_total`, `w_acc`, `w_nlt`, `w_dalitz`, `w_vk`), `splot_summary_<CH>.yaml` e, com `splot_plots`, os plots |
| `train` | dado da sideband (fundo) e MC no intervalo do fit × `w_total` (sinal) | BDT em k-fold pelo número do evento: uGB do `hep_ml` (`classifier: ugb`, com a eficiência do sinal plana no square Dalitz) ou XGBoost | `<dir>/<CH>/mva/models/`: `model_fold<k>.pkl` (uGB) ou `.json` (XGBoost), `model_meta.yaml` (variáveis, folds e as versões das bibliotecas) e os plots do treino |
| `apply` | dado, MC e o modelo | score de cada candidato com o modelo do fold que não o viu (`mva.fold_mode: event`) ou a média dos k modelos (`mean`) | `<dir>/<CH>/mva/scores/<data\|mc>/scores_<arquivo>.root` (`XGB_PROB`, linha a linha com a entrada) |
| `threshold` | scores, dado e MC; com `use_splot`, os pesos e o resumo do sPlot | FOM = S/√(S+B) e pureza na janela μ ± 2σ do fit sem corte. Com `fom: sideband` (padrão, o método do PID tight), S = S do fit sem corte × eficiência do MC na janela e B = exponencial da sideband extrapolada para a janela. Com `fom: fit`, o dado é ajustado de novo em cada corte de `fit_efficiencies`, e S e B (combinatório + cross-feeds) são os rendimentos do fit na janela. Depois, fits de massa sem e com o corte (por bloco de run com `use_splot`) e o Dalitz antes e depois do corte, com a razão depois/antes por bin (dado e MC sem peso, \|m − m_B\| < 50 MeV), em 2D e em 1D | `output.threshold_dir`: `threshold_<CH>.yaml` e os plots |
| `final` | entrada + scores (+ corte) | copia cada arquivo de entrada com as colunas novas: o score; `SQDP_MPRIME` e `SQDP_THETAPRIME` nos canais não simétricos (do `sq_pair`); e `w_total` e `w_acc` no MC com `use_splot` | `output.root_dir`: `.root` sem corte (`output.root_uncut`) e, com `apply_threshold`, `.root` só com score > corte (`output.root_cut`); `mva_cut_<CH>.yaml` (corte, de onde veio, N antes/depois e eficiência do dado e do MC, arquivo por arquivo) |

**Plots do threshold:**
- `MVA_OUTPUT`: score do MC de sinal, da sideband e de todo o dado;
- `FOM`: FOM e pureza × corte, com a FOM máxima marcada;
- `EFFICIENCY`: eficiência do sinal e da sideband × corte;
- `SIG_VS_BKG_EFF`: eficiência do sinal × do fundo, com o ponto do corte;
- `MASS`: massa sem e com o corte;
- `MASS_FIT_<CH>_before/after`: fits sem e com o corte;
- `DALITZ_MVA_RATIO`, `DALITZ_MVA_RATIO_1D` e `DALITZ_MVA_1D`.

## Ligar e desligar (`steps`, `use_splot`)

```yaml
steps:
  splot: true
  splot_plots: true
  train: true
  apply: true
  threshold: true
  apply_threshold: true
use_splot: true
```

| chave | `true` | `false` |
|---|---|---|
| `splot` | roda o sPlot | usa os arquivos do sPlot que já existem (ou nenhum, com `use_splot: false`) |
| `splot_plots` | grava os plots de validação do sPlot | só os pesos e o resumo |
| `train` | treina o modelo | usa o modelo que já existe (`mva.model_dir`, ou o da pasta de saída) |
| `apply` | aplica o modelo e grava os `.root` finais | não aplica; com `apply_threshold`, os scores que já existem ainda viram `.root` |
| `threshold` | faz a varredura da FOM e os plots | não faz |
| `apply_threshold` | grava também os `.root` **cortados** (`output.root_cut`) | só os `.root` sem corte (`output.root_uncut`) |
| `use_splot` | o threshold usa os blocos de run, os cross-feeds e os pesos do MC do sPlot; os `.root` do MC levam `w_total` e `w_acc` | nada depende do sPlot: o dado entra num bloco só, os cross-feeds de `channels.<CH>.crossfeeds` são ajustados no próprio threshold, e o peso do MC é `threshold.mc_weight` |

O corte aplicado é `channels.<CH>.threshold_value`:
- `null`: usa o corte da FOM máxima, que vem do `threshold_<CH>.yaml`;
- um número: usa esse valor e não precisa do threshold.

## Saídas (`output`)

```yaml
output:
  dir: "RESULTS"
  threshold_dir: null
  root_dir: null
  root_uncut: "{kind}/{name}_mva.root"
  root_cut: "{kind}/{name}_mvacut.root"
```

| chave | o que é |
|---|---|
| `dir` | pasta de saída de tudo (`<dir>/<CH>/{splot,mva,threshold,final}`), relativa à pasta do config ou absoluta |
| `threshold_dir` | caminho dos plots e do `threshold_<CH>.yaml`. Com `{CH}`, o canal entra onde está o `{CH}`; sem `{CH}`, fica em `<threshold_dir>/<CH>/`. Com `null`, fica em `<dir>/<CH>/threshold/` |
| `root_dir` | caminho dos `.root` finais e do `mva_cut_<CH>.yaml` (`{CH}` idem). Com `null`, fica em `<dir>/<CH>/final/` |
| `root_uncut` | nome do `.root` com o score, **sem corte**; `null` = não grava |
| `root_cut` | nome do `.root` só com score > corte (com `apply_threshold`); `null` = não grava |

Nos nomes:
- `{name}` = o arquivo de entrada sem `.root`;
- `{kind}` = `data` ou `mc` (no padrão, é a subpasta);
- `{CH}` = o canal.

Os dois nomes precisam ser diferentes entre si e diferentes do arquivo de entrada. Por isso, use `{name}`.

## Nomes das branches

Todo nome de branch que o pacote lê está no config. Para ntuplas com outros nomes, é só trocar aqui.

| onde | o quê |
|---|---|
| `branches.mass` | massa do B (MeV), ex.: `"B_M_{CH}"` ou `"Bu_M"` |
| `branches.event` | número do evento (escolhe o fold do k-fold) |
| `branches.run` | número do run (blocos de run do sPlot) |
| `branches.track_momentum` | momentos dos traços: `"p{i}_P{c}"` ou um molde por traço, `["K1_P{c}", "K2_P{c}", "Km_P{c}"]`. Ordem: traços 1 e 2 com a carga do B, 3 com a oposta (KPIPI: K, π, π; KPIK: K, π, K) |
| `branches.two_body_mass` | massas de dois corpos do sPlot; `null` = calcula dos momentos |
| `channels.<CH>.branches` | qualquer um dos de cima só para um canal (ex.: `{mass: "Bu_M"}`) |
| `mva.features.<variável>.branch` | nome da variável do BDT na ntupla. Sem `branch`, vale a branch com o mesmo nome do modelo, ou a receita do `engineered` |
| `engineered` | receitas das variáveis construídas (`Pointing_PT`, `B_FDRHO`, `MAX_GHOST`, ...), com os nomes das branches que elas usam |

As variáveis de `mva.features` também levam o painel do `FEATURES_<CH>`:
- `label`;
- `range`;
- `log_y` (eixo y em log).

## Mandar o modelo para outra pessoa

A pessoa recebe:
- a pasta `MVA_splot_IMPORT` inteira;
- o modelo de cada canal.

Com isso, ela roda só a aplicação, o threshold e o corte, nas ntuplas dela, com o `config_apply.yaml`.

**1. Quem treinou: copiar o modelo.** O modelo é a pasta do `model_meta.yaml` mais os arquivos dos folds:
- no pipeline principal: `Analysis/MVA/RESULTS_MVA/<CH>/TRAIN/models/` (`model_meta.yaml` + `fold0..4.pkl`);
- treinado aqui: `<dir>/<CH>/mva/models/`.

Copie uma pasta por canal para `MVA_splot_IMPORT/models/<CH>/`:

```bash
cd Analysis
for CH in KKK KPIPI KPIK PIPIPI; do
  mkdir -p MVA_splot_IMPORT/models/$CH
  cp MVA/RESULTS_MVA/$CH/TRAIN/models/model_meta.yaml MVA/RESULTS_MVA/$CH/TRAIN/models/fold*.pkl MVA_splot_IMPORT/models/$CH/
done
python -c "import sklearn, hep_ml, numpy; print(sklearn.__version__, hep_ml.__version__, numpy.__version__)"
tar czf MVA_splot_IMPORT.tgz MVA_splot_IMPORT
```

Mande também as versões do `scikit-learn`, do `hep_ml` e do `numpy`. O `.pkl` do uGB só abre com versões compatíveis. Os modelos treinados aqui guardam isso no `model_meta.yaml`, e a aplicação avisa se as versões forem diferentes.

**2. Quem recebe: preencher o `config_apply.yaml`.**

| bloco | o que preencher |
|---|---|
| `channels.<CH>` | `data`, `mc` (arquivo, lista ou glob), `tree`, `fit_range_mev`, `sideband_mev`, `threshold_value` (`null` = corte da FOM máxima); `active: false` desliga um canal |
| `branches` | `mass`, `event` e `track_momentum` com os nomes da ntupla dele |
| `mva.features` | o nome na ntupla de cada variável do modelo (`branch: null` = o mesmo nome) |
| `engineered` | os nomes usados por `Pointing_PT`, `B_FDRHO` e `MAX_GHOST` |
| `mva.model_dir` | a pasta dos modelos (`"models/{CH}"`) |
| `mva.fold_mode` | `event` (o modelo do fold de cada candidato, precisa do número do evento) ou `mean` (a média dos 5 modelos) |
| `threshold.mc_weight` | `null` (MC sem peso) ou uma branch de peso do MC dele |
| `output` | a pasta de saída, o caminho dos plots do threshold, o caminho dos `.root` e os nomes dos `.root` sem corte e cortados |

**3. Quem recebe: rodar.**

```bash
pip install numpy pandas pyyaml uproot iminuit scipy scikit-learn hep_ml xgboost joblib pyarrow matplotlib
cd MVA_splot_IMPORT
python run.py --config config_apply.yaml --channel KKK --step all
snakemake -s Snakefile -j4 --config mvasplot_config=config_apply.yaml
```

O `python run.py` roda um canal; o `snakemake` roda todos os canais ativos.

**4. O que sai** (com o `config_apply.yaml` como está):
- `RESULTS_APPLY/<CH>/mva/scores/`: o score de cada arquivo;
- `RESULTS_APPLY/<CH>/threshold/`: `threshold_<CH>.yaml` (corte, FOM, eficiências, fits) e os plots;
- `RESULTS_APPLY/<CH>/final/{data,mc}/<arquivo>_bdt.root`: tudo, com o score;
- `RESULTS_APPLY/<CH>/final/{data,mc}/<arquivo>_bdtcut.root`: só score > corte;
- `RESULTS_APPLY/<CH>/final/mva_cut_<CH>.yaml`: o resumo.

**Como funciona:**
- **Score:** sai do modelo dele, com as variáveis lidas das ntuplas dele.
- **FOM:** é refeita nos dados dele, com o mesmo método: fit de massa sem corte, S pela eficiência do MC na janela e B pela sideband. Assim, o corte é o ótimo para a amostra dele.
- **Corte fixo:** para usar o mesmo corte de quem treinou, ponha o número em `channels.<CH>.threshold_value`.
- **k-fold:** cada candidato usa o modelo do fold `número do evento % 5`. Para eventos que entraram no treino, esse é o modelo que não os viu. Para eventos novos, qualquer fold serve, e `fold_mode: mean` dispensa o número do evento.

## O que cada etapa precisa

Uma etapa desligada usa o que já estiver gravado. O Snakemake avisa, antes de começar, se faltar algum arquivo.

| etapa | precisa de |
|---|---|
| `splot` | dado, MC, cross-feeds, `fit_range_mev`, `sideband_mev`, `branches.mass/run/event`, os momentos dos traços, `nLongTracks` e as variáveis dos reweighters |
| `train` | dado (sideband), MC; os pesos do sPlot se `signal_weights` não for `none` |
| `apply` | o modelo (deste treino ou `mva.model_dir`), dado e/ou MC com as variáveis do modelo e `branches.event` (com `fold_mode: event`) |
| `threshold` | scores, dado, MC, `fit_range_mev`, `sideband_mev`, os momentos dos traços; com `use_splot`, o `splot_summary_<CH>.yaml` e os pesos do sPlot (`mc_weight: splot`); sem `use_splot`, os arquivos dos cross-feeds (se houver) |
| `final` | scores; o `threshold_<CH>.yaml` se `apply_threshold` estiver ligado sem `threshold_value`; os pesos do sPlot com `use_splot` |

Exemplos:
- **só o sPlot:** `splot: true` e o resto `false`;
- **só o modelo:** `train: true` e o resto `false`;
- **modelo pronto + corte da FOM, sem sPlot:** o `config_apply.yaml`;
- **modelo pronto + corte fixo:** o `config_apply.yaml` com `threshold: false` e `threshold_value` em cada canal;
- **trocar só o corte:** um `threshold_value` novo, rodando com `--forcerun mvasplot_final_<CH>`.

O Snakemake refaz uma etapa quando as entradas mudam, mas não quando só o YAML muda. Depois de mudar uma opção, use `--forcerun mvasplot_<etapa>_<CH>`.

## Entradas que o pacote espera

- **Dado:** candidatos do canal já selecionados (antes do BDT), cobrindo o intervalo do fit (`fit_range_mev`) e a sideband (`sideband_mev` e `mva.background_min_mev`).
- **MC de sinal:** truth-matched, com a mesma seleção.
- **Cross-feeds:** MC de outros canais reconstruído na hipótese deste canal, com a mesma seleção (opcional).
- **Traços:** 1 e 2 com a carga do B, 3 com a oposta (`charges`).
- **Branches:** ver [Nomes das branches](#nomes-das-branches). As variáveis de `splot.compare` que faltarem são só puladas.
- **Arquivos:** cada um pode ser um arquivo, uma lista ou um glob, e `{CH}` vira o canal. Dois arquivos do mesmo tipo (dado ou MC) não podem ter o mesmo nome, porque as saídas usam esse nome.

## Chaves do `config.yaml`

| chave | significado |
|---|---|
| `base` | outro YAML de onde vem tudo o que este não tem; os blocos se juntam chave a chave, e `null` apaga um bloco da base |
| `n_threads`, `python` | threads por job e o Python que roda as etapas |
| `output` | ver [Saídas](#saídas-output) |
| `use_splot` | ver [Ligar e desligar](#ligar-e-desligar-steps-use_splot) |
| `branches`, `engineered` | ver [Nomes das branches](#nomes-das-branches); `engineered`: `fd_rho` (distância de voo do B no plano transverso, de `end_vertex` e `pv`), `pointing_pt`, `sum`, `min`, `max` de branches e `scale` |
| `channels.<CH>` | `active`, espécies, cargas, árvore, arquivos, cross-feeds (`file`, `range_mev`, `mass_guess_mev`), `fit_range_mev`, `sideband_mev`, `mass_model.options`, `threshold_value`; opcionais: `branches`, `dalitz.pair` / `dalitz.fold` / `dalitz.sq_pair` (par do square Dalitz: m′ do par (a, b) e θ′ = ângulo entre o terceiro traço e o a no repouso de (a, b); sem ele, vale o `pair`; KPIPI e KPIK usam o par 23, em que o MC foi gerado plano), `background_min_mev` / `background_max_mev` |
| `splot.fit_bins` | bins do fit de massa; `0` = fit não binado |
| `splot.signal_mc`, `splot.data_fit` | `[chute, min, max]` de cada parâmetro, em MeV; `data_fit.scale` é o fator que multiplica as larguras do MC no fit do dado (também no threshold) |
| `splot.option_bounds` | `[chute, min, max]` dos parâmetros das opções do modelo; nas caudas, `null` = chute do fit do MC de sinal |
| `splot.crossfeed_fit`, `use_crossfeeds` | ajuste CB + CB do MC de cada cross-feed (no sPlot, ou no threshold sem `use_splot`) e se eles entram no fit |
| `splot.blocks`, `use_blocks`, `auto_blocks`, `mc_period_order` | blocos de run (`{nome: {runs: [r0, r1], mc: [amostras]}}`); vazio = automático: cada amostra de MC de `mc_period_order` com o período dela no dado (maiores buracos de RUNNUMBER de cada polaridade); `use_blocks` vazio = todos |
| `splot.nlt_bins`, `multiplicity_branch` | w_nLT: bins de quantis do dado e a branch da multiplicidade |
| `splot.reweighter` | GBReweighter: `dalitz` (vars `null` = m′, θ′ e os eixos do Dalitz), `kinematics_vertex` (+ as variáveis do BDT com `with_mva_features`), `acceptance`; `params` de cada um, `folds`, `n_max`, `w_max` (teto do multiplicador) e `closure_n_max` |
| `splot.validation_groups` | ordem dos plots de validação (`mva` = as variáveis do BDT, `dalitz` = m² dos pares, m′ e θ′) |
| `splot.compare` | `[variável, rótulo, transformação]`, com transformação `null`, `log10`, `1m_log10` (log₁₀(1 − x)) ou `gev`; `@1/@2/@3` no rótulo vira o nome do traço |
| `mva.features` | variáveis do BDT, cada uma com `branch`, `label`, `range` e `log_y`: o mesmo set nos quatro canais, sem momento das filhas, nada muito correlacionado e nunca uma variável junto com a versão χ² dela (`Pointing_PT`, `B_DELTAR_05_CC_CONE_ASYM_PT`, `B_SUM_IPCHI2_OWNPV`, `B_IPCHI2_OWNPV`, `B_VCHI2DOF`, `B_MAXDOCA`, `B_FDRHO`, `B_ETA`, `MAX_GHOST`) |
| `mva.model_dir` | `null` = o modelo treinado aqui; um caminho (`{CH}` = canal) = modelo pronto, deste pacote ou do `Analysis/MVA` (com `steps.train: false`) |
| `mva.fold_mode` | `event` = modelo do fold de cada candidato; `mean` = média dos k modelos |
| `mva.classifier`, `mva.ugb` | `ugb` (uGB do `hep_ml`, `BinFlatnessLossFunction` em m′ e θ′: `flatness` é o peso da planura, `flatness_bins` os bins por eixo, `max_per_class` os eventos por classe em cada treino) ou `xgboost` |
| `mva.params` | hiperparâmetros do XGBoost (só com `classifier: xgboost`) |
| `mva.train_weight_cap` | no treino, o peso do sinal acima deste quantil é cortado (`null` = sem corte); as métricas usam o peso inteiro |
| `mva.background_min_mev`, `background_max_mev` | fundo do treino: dado com massa nesse intervalo (`null` = sem limite superior); o canal pode sobrescrever |
| `mva.max_background` | limite opcional de eventos de fundo no treino (`null` = todos) |
| `mva.reflection_veto_mev` | meia-largura do veto das reflexões no fundo do treino (`null` = sem veto) |
| `mva.signal_weights` | sinal do treino (MC no intervalo do fit): `weight` (pesado por `w_total`), `select` (MC com `w_total > 0`, sem peso) ou `none` (todo o MC, sem peso, e o treino não depende do sPlot) |
| `mva.n_estimators`, `early_stopping_rounds`, `plateau_fraction` | árvores do XGBoost; `early_stopping_rounds: null` = sem parada antecipada; com parada, `plateau_fraction` guarda as árvores até essa fração da melhora da logloss |
| `threshold.fom`, `fit_efficiencies` | `sideband` (padrão, método do PID tight) ou `fit` (S e B do fit do dado em cada corte, nas eficiências de sinal da lista) |
| `threshold.scan` | `[início, fim, n_pontos]` dos cortes da varredura pela sideband (curva de eficiências e, com `fom: sideband`, a FOM) |
| `threshold.lambda_fixed` | `fom: sideband`: B com a inclinação da sideband do fit sem corte (`true`) ou reajustada a cada corte |
| `threshold.fits_per_block` | fits de massa sem e com o corte também em cada bloco (com `use_splot`) |
| `threshold.mc_weight` | peso do MC na eficiência do sinal: `splot` (`w_total`), `null` (sem peso) ou uma branch de peso do MC |
| `threshold.dalitz_*` | janela de massa, bins dos Dalitz, bins da razão e das projeções 1D |
| `plots.font_size` | tamanho da fonte dos plots do treino e do threshold |

## Snakemake

**Sozinho**, com o config da pasta ou outro:

```bash
snakemake -s MVA_splot_IMPORT/Snakefile -j4
snakemake -s MVA_splot_IMPORT/Snakefile -j4 --config mvasplot_config=/caminho/meu_config.yaml
```

**Dentro de outro Snakefile:**

```python
config.setdefault("mvasplot_config", "/caminho/meu_config.yaml")
include: "MVA_splot_IMPORT/Snakefile"

rule all:
    default_target: True
    input: rules.mvasplot_all.input
```

Detalhes da integração:
- **Regras:** cada etapa e canal vira uma regra `mvasplot_<etapa>_<CH>`, e `mvasplot_all` pede tudo o que está ligado.
- **Dependências:** saem das listas de entrada. Se o dado de entrada for saída de uma regra do outro pipeline, o Snakemake encadeia sozinho.
- **Lista explícita em vez de glob:** use lista quando os arquivos ainda não existirem no início do workflow. Um glob vazio tira o canal do workflow, com um aviso.
- **Regra padrão:** o Snakemake usa a primeira regra como padrão. Por isso, a regra principal do outro pipeline leva `default_target: True` (ou vem antes do `include`).
- **Config:** a ordem de busca é `config["mvasplot_config"]`, depois `$MVASPLOT_CONFIG`, depois o `config.yaml` da pasta.
- **Threads:** cada regra declara `threads: n_threads`, e o Snakemake repassa o número para `run.py --threads`.

**Sem Snakemake:**

```bash
python MVA_splot_IMPORT/run.py --config config.yaml --channel KKK --step all
python MVA_splot_IMPORT/run.py --config config.yaml --channel KKK --step final
```

## Estrutura

```
MVA_splot_IMPORT/
  config.yaml        toda a configuração (cadeia inteira)
  config_apply.yaml  só aplicar um modelo pronto (herda do config.yaml)
  Snakefile          regras mvasplot_<etapa>_<CH> e mvasplot_all
  run.py             uma etapa (ou todas) de um canal
  mvasplot/
    config.py      leitura do YAML (com base:), canais, nomes das branches, etapas, caminhos de entrada e saída
    features.py    variáveis construídas
    kinematics.py  square Dalitz (sem DTF) e veto de reflexões
    massfit.py     Gauss, Crystal Ball, CB duplo, exponencial
    splot.py       blocos de run, fits e sWeights por bloco, testes, correção do MC
    reweighting.py w_nLT, GBReweighter em folds e o fechamento (AUC)
    dalitz.py      variáveis do Dalitz dos momentos e a razão do Dalitz com/sem corte
    validation.py  plots do sPlot
    mva.py         treino k-fold (uGB ou XGBoost), leitura dos modelos, aplicação
    threshold.py   FOM e pureza, fits sem e com corte, razão do Dalitz e os .root finais (sem corte e cortados)
    plots.py       plots do treino e do threshold
```

Dependências: numpy, pandas, pyyaml, uproot, iminuit, scipy, scikit-learn, xgboost, hep_ml, joblib, pyarrow, matplotlib (mplhep opcional; snakemake para as regras).
