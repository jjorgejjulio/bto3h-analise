#!/usr/bin/env bash
# Guarda o resultado da ultima rodada para o notebook study_selections/FINAL/notebook/final_notebook.ipynb, fora de
# tudo o que o limpar_resultados.sh / run_pipeline.sh apagam, e depois apaga o resto dos dados e resultados velhos.
#
#   bash guardar_pos_mva.sh            move e apaga (pede confirmacao)
#   bash guardar_pos_mva.sh --sim      sem confirmacao
#
# Vai para <data_root>/FINAL_NOTEBOOK/ (a versao anterior dessa pasta e substituida):
#   <CH>/l5_{data,mc}_<CH>_mvacut__*.root      dado e MC de sinal depois do corte do MVA (<data_root>/<CH>/MVA/FINAL)
#   CROSSFEED/<SRC>_<DST>.root e .yaml         amostras de misID ate o L4 e as contagens (<data_root>/CROSSFEED/final)
#   MVA/mva_cut_<CH>.yaml, threshold_<CH>.yaml corte do MVA e eficiencia dele no MC (MVA/RESULTS_MVA/<CH>)
#   crossfeed_efficiency_final.yaml            tabela de eficiencia dos cross-feeds (CROSSFEED_EFFICIENCY)
set -euo pipefail

ANALYSIS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINAL="$ANALYSIS/study_selections/FINAL"
DATA_ROOT="${BTOHHH_OUTPUT_DIR:-/courses/analises/Jorge_data}"
DEST="$DATA_ROOT/FINAL_NOTEBOOK"
CHANNELS="KKK KPIPI KPIK PIPIPI"

if pgrep -af 'snakemake|mva_pipeline|run_final_fit|steps/step_' > /dev/null; then
  echo "ERRO: tem coisa do pipeline rodando -- espere acabar (ou mate) antes"; exit 1
fi

for ch in $CHANNELS; do
  for kind in data mc; do
    ls "$DATA_ROOT/$ch/MVA/FINAL/l5_${kind}_${ch}_mvacut"*.root > /dev/null 2>&1 \
      || { echo "ERRO: falta $DATA_ROOT/$ch/MVA/FINAL/l5_${kind}_${ch}_mvacut*.root -- nada foi mexido"; exit 1; }
  done
  [[ -f "$ANALYSIS/MVA/RESULTS_MVA/$ch/FINAL/mva_cut_$ch.yaml" ]] \
    || { echo "ERRO: falta MVA/RESULTS_MVA/$ch/FINAL/mva_cut_$ch.yaml -- nada foi mexido"; exit 1; }
done
ls "$DATA_ROOT/CROSSFEED/final/"*.root > /dev/null 2>&1 \
  || { echo "ERRO: falta $DATA_ROOT/CROSSFEED/final/*.root -- nada foi mexido"; exit 1; }

echo "guarda em $DEST (substitui o que estiver la):"
for ch in $CHANNELS; do du -sh "$DATA_ROOT/$ch/MVA/FINAL"; done
du -sh "$DATA_ROOT/CROSSFEED/final"
echo "depois apaga o resto dos dados e resultados velhos (limpar_resultados.sh)"
if [[ "${1:-}" != "--sim" ]]; then
  read -r -p "continuar? [s/N] " ok
  [[ "$ok" == "s" || "$ok" == "S" ]] || { echo "nada foi mexido"; exit 0; }
fi

rm -rf "$DEST"
mkdir -p "$DEST/CROSSFEED" "$DEST/MVA"
for ch in $CHANNELS; do
  mkdir -p "$DEST/$ch"
  mv "$DATA_ROOT/$ch/MVA/FINAL/l5_"*"_${ch}_mvacut"*.root "$DEST/$ch/"
  cp "$ANALYSIS/MVA/RESULTS_MVA/$ch/FINAL/mva_cut_$ch.yaml" "$DEST/MVA/"
  [[ -f "$ANALYSIS/MVA/RESULTS_MVA/$ch/THRESHOLD/threshold_$ch.yaml" ]] \
    && cp "$ANALYSIS/MVA/RESULTS_MVA/$ch/THRESHOLD/threshold_$ch.yaml" "$DEST/MVA/"
done
mv "$DATA_ROOT/CROSSFEED/final/"* "$DEST/CROSSFEED/"
[[ -f "$FINAL/CROSSFEED_EFFICIENCY/crossfeed_efficiency_final.yaml" ]] \
  && cp "$FINAL/CROSSFEED_EFFICIENCY/crossfeed_efficiency_final.yaml" "$DEST/"
date -Iseconds > "$DEST/guardado_em.txt"
git -C "$ANALYSIS" log --oneline -1 >> "$DEST/guardado_em.txt"

bash "$ANALYSIS/limpar_resultados.sh" --sim
echo "pronto: $DEST"
du -sh "$DEST"
