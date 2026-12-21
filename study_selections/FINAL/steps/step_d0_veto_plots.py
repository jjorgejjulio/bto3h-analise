"""CLI fina pra utils_selections.plot_d0_veto.run_d0_veto_plots -- SO leitura/plot (nunca refit, nunca reaplica o
veto, ver docstring de plot_d0_veto.py), usada pela regra Snakemake "d0_veto_plots" (separada de "veto" de
proposito -- ver comentario no Snakefile."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse

import yaml

from utils_selections import datasets
from utils_selections.plot_d0_veto import run_d0_veto_plots


def main():
    parser = argparse.ArgumentParser(description="Plots de diagnostico do D0 veto (pre/pos PID, antes/depois do veto)")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--veto-config", default=None,
                         help="YAML do canal (configs/veto/veto_<CH>.yaml) -- so usado pra ler "
                              "results_root/d0_veto_plots (normalize/nbins/show_veto_window); "
                              "opcional, defaults se ausente.")
    parser.add_argument("--paths-config", default="configs/paths.yaml")
    args = parser.parse_args()

    results_root = datasets.results_root(args.paths_config)
    d0cfg = {}
    if args.veto_config:
        with open(args.veto_config, "r") as f:
            cfg = yaml.safe_load(f) or {}
        d0cfg = cfg.get("d0_veto_plots") or {}

    run_d0_veto_plots(
        channel=args.channel, results_root=results_root,
        normalize=d0cfg.get("normalize", False),
        nbins=d0cfg.get("nbins", 100),
        show_veto_window=d0cfg.get("show_veto_window", True),
    )
    from utils_selections.veto_check import check_channel
    check_channel(args.channel, results_root=results_root, paths_config=args.paths_config)


if __name__ == "__main__":
    main()
