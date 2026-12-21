#!/usr/bin/env bash
# Roda TODAS as etapas que estao true em configs/paths.yaml (active_channels) -- e SO elas.
# Uma etapa false nao tem regra no Snakefile: o que ela produziria tem que estar no disco.
#
#   bash run_pipeline.sh        roda em background com 4 jobs (log em run_all.log)
#   bash run_pipeline.sh 8      idem, com 8 jobs
#   bash run_pipeline.sh -n     so mostra as etapas que vao rodar (nao roda nada)
#
# Antes de rodar APAGA todos os resultados e dados velhos (Analysis/limpar_resultados.sh --sim): RESULTS_*, final_mass,
# CROSSFEED_EFFICIENCY, MVA/RESULTS_MVA, FINAL_FIT/RESULTS_FINAL_FIT e <data_root>/<CH>, <data_root>/CROSSFEED
#
# Acompanhar: tail -f run_all.log   |   progresso: grep "steps (" run_all.log | tail -1
set -euo pipefail
cd "$(dirname "$0")"

if [ "${1:-}" = "-n" ]; then
  exec snakemake -n --forceall --quiet rules
fi

J="${1:-4}"
if pgrep -f "snakemake -j" > /dev/null; then
  echo "ja tem um snakemake rodando (pgrep -af snakemake): pare ele antes"; exit 1
fi
bash ../../limpar_resultados.sh --sim
snakemake --unlock > /dev/null 2>&1 || true
nohup snakemake -j "$J" --forceall --rerun-incomplete > run_all.log 2>&1 &
echo "rodando (pid $!): so as etapas true do configs/paths.yaml"
echo "  acompanhar: tail -f run_all.log"
echo "  progresso:  grep 'steps (' run_all.log | tail -1"
