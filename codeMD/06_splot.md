# 6. sPlot e correção do MC

Código: `utils_selections/splot.py` (sPlot, leitura, plots e saídas) e `utils_selections/mccorr.py` (correção do MC), chamados por `steps/step_splot.py --channel <CH>` (regra `splot_<CH>`). Ferramentas do GBReweighter e do fechamento: `utils_selections/mcreweight.py`. Blocos de run: `utils_selections/runblocks.py`. Config: `configs/splot/splot.yaml`. Modelo de massa: `fits/mass_model.yaml` (ver [11_modelo_de_massa.md](11_modelo_de_massa.md)).

## O que faz

1. **Blocos de run.** Cada amostra de MC é casada com o período dela no dado. Para cada polaridade, as amostras de MC dela (na ordem do `paths.yaml`) dividem os runs do dado da mesma polaridade nos maiores buracos de RUNNUMBER. Com o dado de 2025 das duas polaridades saem cinco blocos: MagDown w21, w28_36 e w43_45, e MagUp w22_25 e w37_43. O KPIPI não tem o MagUp w37_43 (`mc_samples_exclude`). Só uma amostra de MC sem dado da polaridade dela fica sem bloco (peso 0). Até 20/11/2026 este texto dizia que o MC MagUp ficava sem bloco, mas isso era do tempo em que o dado MagUp estava comentado no `paths.yaml`. `run_blocks` no `splot.yaml` põe os runs à mão. Os blocos vão para o `splot_summary_<CH>.yaml`, e o MVA e o fit final leem os mesmos.
2. **Fit e sWeights por bloco.** Em cada bloco:
   - a forma do sinal vem do MC do bloco;
   - o fit de massa é feito no dado do bloco (sinal + combinatório + peakings);
   - os sWeights (Pivk & Le Diberder) saem do refit só dos rendimentos, com a forma fixa.

   Confere Σ w_s = N_s e Σ_s w_s = 1. Se o fit ou as somas falharem, nada é gravado.
3. **Correção do MC** (receita da análise; `mccorr.py`, bloco `correction` do `splot.yaml`):
   - **w_PID = w_nLT**, porque ainda não há PIDCalib. É a razão dado (sWeights) / MC do nLongTracks em 15 bins de quantis do dado, por bloco.
   - **GBReweighter por bloco:** o MC entra com peso w_nLT e o alvo é o dado sWeighted. As variáveis de treino (`vars.train`) são o nLongTracks (que também entra antes pelo w_nLT), a cinemática do B e dos traços (p, p_T, η), o vértice do B (IPχ², FDχ², DIRA, χ²/ndf, max DOCA), a max ghost prob, a assimetria de p_T no cone 0.5 e o Dalitz (`@dalitz`: os eixos do Dalitz do canal, m′ e θ′). As outras variáveis da validação (FD ρ, Pointing, nTracks, φ, IPχ² dos traços, m² do par de mesmo sinal) servem só para conferir e ficam marcadas "NOT in the reweighting".
   - **Pesos:** w_mc = w_nLT × w_GB, com 2 folds (cada candidato recebe o peso do modelo que não o viu). O teto do multiplicador é 20, porque o MC é plano no Dalitz e o dado tem o φ(1020). Cada bloco é escalado para o N_sig dele.
   - **Hiperparâmetros: Optuna** (TPE, 12 tentativas, max_depth 3–5). Ele roda nos 70% de treino; os outros 30% ficam como TESTE. O objetivo é |AUC − 0.5| mais uma penalidade pequena de N_eff e de pesos no teto. Os melhores vão para `optuna_best` no `splot.yaml`, junto com a lista de variáveis; se a lista mudar, o Optuna roda de novo.
   - **Aceitância:** sem correção por enquanto. `w_acc` = w_nLT.
   - **sWeights negativos no GBReweighter:** entram com sinal (hep_ml 0.8.0, `ReweightLossFunction`). Só a soma de uma folha que fica negativa vai a 0.
4. **Fechamento** no conjunto de teste, com o classificador fixo nas variáveis de treino. O AUC usa os sWeights com sinal e vem com bootstrap, total e por bloco, para MC sem correção, MC × w_nLT e MC × w_mc. A meta é AUC ≤ 0.53.
5. **Validação:** dado sWeighted × MC sem correção × MC × w_nLT × MC × w_mc, com o pull embaixo. O χ²/ndf de cada variável e etapa vai para o resumo.

## PID

Não há correção de PID nesta etapa, porque não temos o PIDCalib. O código confere que nenhuma variável de PID (ProbNN, PID_*, IsMuon) entra na correção do MC nem nas entradas do MVA, e para se entrar. As features do MVA de hoje (Pointing, assimetria de p_T, IPχ², χ² do vértice, max DOCA, FD ρ, η, ghost prob) não têm PID.

**Pendência:** correção de PID (PIDCalib2 ou reamostragem de ProbNN) a ser feita antes das eficiências finais e do w_acc.

## Saídas

| arquivo | conteúdo |
|---|---|
| `<data_root>/<CH>/SPLOT/sweights_<CH>__<amostra>.root` | um por arquivo de dado, linha a linha com a entrada: `entry`, `in_fit_range`, `block` (−1 = fora), `sw_sig`, `sw_comb`, `sw_xf_<SRC>` |
| `<data_root>/<CH>/SPLOT/mc_weights_<CH>__<amostra>.root` | um por arquivo de MC, linha a linha: `entry`, `in_fit_range`, `w_mc`, `w_acc` (= w_nLT por enquanto), `w_nlt`. 0 fora do intervalo e fora dos blocos |
| `RESULTS_<CH>/SPLOT/splot_summary_<CH>.yaml` | blocos, fits, sWeights; `table` (AUC de teste sem → antiga → nova, χ²/ndf do nLongTracks, N_eff); `correction` (hiperparâmetros e fonte, Optuna, N_eff/teto/limite do log por bloco, varredura do w_max, sWeights negativos, eventos de score alto); `closure` (teste por bloco com bootstrap, importância); χ²/ndf por variável e etapa |
| `RESULTS_<CH>/SPLOT/splot_closure_ROC_<CH>.pdf` | ROC no teste (sem correção, w_nLT, w_final); o AUC por bloco fica no summary |
| `RESULTS_<CH>/SPLOT/splot_weights_<CH>.pdf` | distribuição de w_nLT e w_final, todos os blocos juntos |
| `RESULTS_<CH>/SPLOT/splot_runs_<CH>.pdf` | candidatos por run, coloridos pelo bloco |
| `RESULTS_<CH>/SPLOT/blocks/` | por bloco: fit de massa (linear e log), forma do sinal no MC e sWeights |
| `RESULTS_<CH>/SPLOT/splot_sweights_<CH>.pdf` | sWeight de cada espécie × massa, um painel por bloco |
| `RESULTS_<CH>/SPLOT/splot_w_nLT_<CH>.pdf` | razão dado/MC do nLongTracks por bloco (diagnóstico) |
| `RESULTS_<CH>/SPLOT/splot_SDP_reweighter_<CH>.pdf` | dado/MC no square Dalitz sem correção e com w_mc, e o pull |
| `RESULTS_<CH>/SPLOT/validation/splot_validation_<CH>_<n>.pdf` | 6 variáveis por PDF: dado sWeighted, MC sem correção, MC × w_nLT e MC × w_mc, com o pull embaixo |

Tabela dos canais: `python steps/step_splot.py --table`.

## Dependências

`hep_ml`, `scikit-learn` e `optuna` (o Optuna usa `sqlalchemy` para o sqlite). Sem o Optuna, use `correction.optuna.mode: never`.
