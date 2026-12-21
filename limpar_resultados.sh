#!/usr/bin/env bash
set -euo pipefail

ONLY_LIST=0
YES=0
case "${1:-}" in
  --listar|-n) ONLY_LIST=1 ;;
  --sim) YES=1 ;;
  "") ;;
  *) echo "uso: bash $0 [--listar | --sim]"; exit 2 ;;
esac

ANALYSIS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINAL="$ANALYSIS/study_selections/FINAL"
PATHS_YAML="$FINAL/configs/paths.yaml"
CHANNELS="KKK KPIPI KPIK PIPIPI PPK PPPI"

[[ -f "$PATHS_YAML" ]] || { echo "ERRO: nao achei $PATHS_YAML (rode de dentro do repo)"; exit 1; }

expand_value() {
  local val="$1"
  val="${val%%#*}"
  val="$(echo "$val" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//; s/^"(.*)"$/\1/; s/^'"'"'(.*)'"'"'$/\1/')"
  if [[ "$val" =~ ^\$\{([A-Za-z_][A-Za-z0-9_]*):-(.*)\}$ ]]; then
    local var="${BASH_REMATCH[1]}" def="${BASH_REMATCH[2]}"
    val="${!var:-$def}"
  fi
  [[ "$val" == "null" || "$val" == "~" ]] && val=""
  if [[ -n "$val" && "$val" != /* ]]; then
    val="$FINAL/$val"
  fi
  echo "$val"
}

DATA_ROOT="$(expand_value "$(grep -E '^[[:space:]]*data_root:' "$PATHS_YAML" | head -1 | sed -E 's/^[[:space:]]*data_root:[[:space:]]*//')")"

INPUT_DIRS=()
while IFS= read -r l; do
  d="$(expand_value "$(echo "$l" | sed -E 's/^[[:space:]]*(mc_)?dir:[[:space:]]*//')")"
  [[ -n "$d" ]] && INPUT_DIRS+=("${d%/}")
done < <(grep -E '^[[:space:]]*(mc_)?dir:' "$PATHS_YAML")

running="$(pgrep -af 'snakemake|master_pipeline|mva_pipeline|run_final_fit|run_fit' || true)"
if [[ -n "$running" ]]; then
  echo "ERRO: tem coisa do pipeline rodando -- espere acabar (ou mate) antes de limpar:"
  echo "$running"
  exit 1
fi

TARGETS=()
for ch in $CHANNELS; do TARGETS+=("$FINAL/RESULTS_$ch"); done
TARGETS+=("$FINAL/RESULTS_CROSSFEED" "$FINAL/RESULTS_PREFLIGHT" "$FINAL/RESULTS_D0_VETO" "$FINAL/final_mass")
TARGETS+=("$FINAL/CROSSFEED_EFFICIENCY" "$FINAL/run_all.log")
for d in "$FINAL"/VETO_D0_*; do [[ -e "$d" ]] && TARGETS+=("$d"); done
TARGETS+=("$ANALYSIS/MVA/RESULTS_MVA" "$ANALYSIS/MVA/RESULTS_MVA_STUDY" "$ANALYSIS/MVA_splot_IMPORT/RESULTS")
TARGETS+=("$ANALYSIS/FINAL_FIT/RESULTS_FINAL_FIT")
if [[ -n "$DATA_ROOT" ]]; then
  DATA_ROOT="${DATA_ROOT%/}"
  if [[ "$DATA_ROOT" == "" || "$DATA_ROOT" == "/" || "$DATA_ROOT" == "$HOME" ]]; then
    echo "ERRO: data_root suspeito ('$DATA_ROOT') -- nao apago nada"; exit 1
  fi
  for ch in $CHANNELS; do TARGETS+=("$DATA_ROOT/$ch"); done
  TARGETS+=("$DATA_ROOT/CROSSFEED")
fi

for t in "${TARGETS[@]}"; do
  for i in "${INPUT_DIRS[@]}"; do
    if [[ "$i/" == "$t/"* ]]; then
      echo "ERRO: $t contem a pasta de ENTRADA $i -- nao apago nada"; exit 1
    fi
  done
done

echo "repo:        $ANALYSIS"
echo "data_root:   ${DATA_ROOT:-<null: datasets dentro de RESULTS_<CH>>}"
echo "entrada (NAO mexe): ${INPUT_DIRS[*]:-nenhuma}"
echo
EXIST=()
for t in "${TARGETS[@]}"; do
  if [[ -e "$t" ]]; then
    EXIST+=("$t")
    printf '  %8s  %s\n' "$(du -sh "$t" 2>/dev/null | cut -f1)" "$t"
  fi
done
if [[ ${#EXIST[@]} -eq 0 ]]; then
  echo "nada para apagar: ja esta limpo."; exit 0
fi
echo
echo "total: $(du -shc "${EXIST[@]}" 2>/dev/null | tail -1 | cut -f1) em ${#EXIST[@]} pastas"
[[ $ONLY_LIST -eq 1 ]] && { echo "(--listar: nada foi apagado)"; exit 0; }

if [[ $YES -eq 0 ]]; then
  echo
  read -r -p "Apagar TUDO isso? (digite sim): " ans
  [[ "$ans" == "sim" ]] || { echo "cancelado, nada foi apagado."; exit 0; }
fi

for t in "${EXIST[@]}"; do
  echo "apagando $t"
  rm -rf -- "$t"
done

echo "pronto: resultados e dados velhos apagados"
