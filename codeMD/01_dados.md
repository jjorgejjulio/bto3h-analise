# 1. Dados e MC de entrada

## Skim do Analysis Productions (`Analysis/ap_skim`)

As ntuplas do Analysis Productions (AP) são grandes demais para ler direto. O `ap_skim` roda no lxplus:
- aplica os cortes loose (`cuts/OfflineSel_BToHHH_loose*.yaml`) em jobs do condor;
- grava a saída no CERNBox, em partes de no máximo 49 GB.

Cada amostra é um YAML em `configs/` com `ap_path`, `cuts_yaml`, `name` e `output_dir`. Os dados de 2025 já estão em `configs/dados_2025/data` (2 amostras) e `configs/dados_2025/mc` (5 amostras). Para rodar:

```bash
./submit.sh configs/dados_2025/*/*.yaml --dry-run
./submit.sh configs/dados_2025/*/*.yaml
```

## Onde o pipeline lê as ntuplas (`configs/paths.yaml`, bloco `input`)

- **Dado:** `input.data.dir`, com uma amostra por período/polaridade. Hoje é `2025r1_magdown`.
- **MC:** `input.mc_samples` define as semanas de produção (`magdown_w21`, `magup_w22_25`, `magdown_w28_36`, `magup_w37_43`, `magdown_w43_45`). Cada canal define `mc_dir` e `mc_tag`, e o KPIPI ainda não tem a `magup_w37_43`.
- **Árvores:** grupo `hhh` (`hhh/DecayTree`) para KKK, KPIPI, KPIK e PIPIPI; grupo `pph` para PPK e PPPI.
- **Diretórios:** podem ser trocados pelas variáveis `BTOHHH_INPUT_DIR` e `BTOHHH_MC_DIR_<CH>`.

Cada amostra continua sendo um arquivo separado em todos os níveis. O sufixo é `__<amostra>`, por exemplo `l4_data_KKK__2025r1_magdown.root`.

## Branches

- **Nomes:** `configs/branch_schemas.yaml` traduz os nomes da tupla para os do pipeline (por exemplo, tira o infixo `HLT2_` do MC).
- **Lista de referência:** `configs/reference_branches_hhh_data_2025.txt` é a lista das branches da tupla de dado de 2025. O `tools/inspect_inputs.py` (regra `preflight`) confere se tudo o que as etapas usam existe.
- **Branches gravadas:** só as que casam com `selection.output_columns.keep` do `paths.yaml`, mais as colunas criadas pelo pipeline. Gravar as ~700 branches deixava a leitura 13× mais lenta.
- **Colunas criadas pelo pipeline:**
  - `B_M_<CH>`: massa do B na hipótese de massa do canal;
  - `B_M12_<CH>`, `B_M13_<CH>`, `B_M23_<CH>`: massas de dois corpos sem DTF;
  - `B_M13_<CH>_<HIP>` e similares: massas numa hipótese alternativa (vetos, reflexões);
  - variáveis derivadas de PID.
- **RNTuple:** uma amostra de MC em RNTuple é convertida com `tools/convert_rntuple_to_ttree.py`.

## Truth matching do MC

Em `selection.mc_truth`, a exigência é `B_BKGCAT == 0`. O MC de cada canal é só o decaimento verdadeiro daquele canal.
