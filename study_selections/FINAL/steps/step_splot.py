"""sPlot + correcao do MC de um canal no nivel pre-MVA (L4 nos HHH, logo depois do veto).

  python steps/step_splot.py --channel KKK        roda o sPlot e a correcao do MC do canal
  python steps/step_splot.py --table              tabela dos canais (AUC de fechamento no TESTE: sem correcao ->
                                                  antiga -> nova; chi2/ndf do nLongTracks; N_eff), dos splot_summary
"""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "8")   # classificador do fechamento: nao pegar todos os nucleos

import yaml

from utils_selections import channels as chreg
from utils_selections import datasets, splot


def table(channels, paths_config=None):
    def f(v, nd=3):
        return "-" if v is None else f"{v:.{nd}f}"

    def auc(p):
        return "-" if not p else f"{p[0]:.3f} ± {p[1]:.3f}" if p[1] is not None else f"{p[0]:.3f}"
    lines = ["| canal | AUC teste: sem correção → w_nLT → w_MC | nLongTracks χ²/ndf: sem → w_nLT → w_MC | "
             "N_eff (w_mc) / N | meta ≤ 0.53 |", "|---|---|---|---|---|"]
    for ch in channels:
        path = os.path.join(datasets.results_root(paths_config), f"RESULTS_{ch}", "SPLOT", f"splot_summary_{ch}.yaml")
        if not os.path.exists(path):
            lines.append(f"| {ch} | (sem {path}) | | | |")
            continue
        with open(path) as fh:
            t = (yaml.safe_load(fh) or {}).get("table") or {}
        if not t:
            lines.append(f"| {ch} | (resumo antigo, sem tabela) | | | |")
            continue
        n = t["nLongTracks_chi2_ndf"]
        lines.append(f"| {ch} | {auc(t['auc_test_uncorrected'])} → {auc(t.get('auc_test_nlt') or t.get('auc_test_old'))} → {auc(t['auc_test_new'])} "
                     f"| {f(n[0], 1)} → {f(n[1], 1)} → {f(n[2], 1)} | {t['n_eff_w_mc'][0]:,.0f} / {t['n_eff_w_mc'][1]:,} "
                     f"| {'sim' if t['goal_auc_le_0.53'] else 'NAO'} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="sPlot (fit de massa + sWeights) e correcao do MC antes do MVA")
    p.add_argument("--channel", choices=list(chreg.CHANNEL_ORDER))
    p.add_argument("--table", action="store_true", help="so a tabela dos canais (dos splot_summary ja gravados)")
    p.add_argument("--channels", nargs="+", default=["KKK", "KPIPI", "KPIK", "PIPIPI"])
    p.add_argument("--paths-config", default=None)
    p.add_argument("--config", default=None, help="default: configs/splot/splot.yaml")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    if a.table:
        print(table(a.channels, a.paths_config))
        return
    if not a.channel:
        p.error("--channel ou --table")
    print(f"[INFO] resumo: {splot.run_channel(a.channel, a.paths_config, config_path=a.config, make_plots=not a.no_plots)}")


if __name__ == "__main__":
    main()
