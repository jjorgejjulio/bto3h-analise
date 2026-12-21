# 4. PID tight e PID update → L3

## PID tight

O corte de PID final é escolhido no L2, maximizando uma FOM com fits de massa do dado:
- sinal = o integral do sinal na janela μ ± 2σ_eff;
- fundo = o combinatório mais os cross-feeds do modelo central.

| canal | método | config | script |
|---|---|---|---|
| KKK, PIPIPI | cortes no ProbNN de cada traço (produto dos três ou corte individual), varredura 1D | `configs/pid_tight_teste/fit_<CH>.yaml` | `steps/PID_TIGHT_teste.py` |
| KPIK, KPIPI | grade 2D: ProbNN do traço diferente (p3) × produto do ProbNN dos outros dois | `configs/pid_tight_anti_simetrico/fit_<CH>.yaml` | `steps/PID_TIGHT_anti_simetrico.py` |
| PPK, PPPI | mesmo motor anti-simétrico | `configs/pid_tight_pph/fit_<CH>.yaml` | `steps/PID_TIGHT_anti_simetrico.py` |

O modelo de massa usado em todos esses fits é o de `fits/fit_models.yaml`, no nível L2. O corte escolhido é gravado como registro em `RESULTS_<CH>/SELECTION/effective_pid_tight_<CH>.yaml`.

## PID update

`configs/pid_update/cuts_<CH>.yaml`: cortes adicionais de DLL (K−π, K−p e similares) por traço, aplicados depois do PID tight. Vale a mesma regra da seleção: só os cortes `RUN3` entram, e hoje o PIPIPI não tem nenhum. Script: `steps/step_pid_update.py`, que grava o registro `effective_pid_update_<CH>.yaml`.

## Gravação do L3

`steps/step_apply_selection.py --level L3` lê o L2, aplica os dois registros e grava `<data_root>/<CH>/PID_TIGHT/l3_*`. Só esse script, e o veto que o chama, escreve L3 e L4.
