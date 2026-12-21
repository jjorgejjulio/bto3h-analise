"""Etapa "selection" de um canal: selecao acumulada (truth matching do MC, HLT1, HLT2, loose, vertice+cinematica,
PID loose) numa passada -> L2 de dado e de MC + relatorios."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse

from utils_selections import channels as chreg
from utils_selections import datasets
from utils_selections.selection_chain import run_selection_chain, run_stage_dalitz_only


def main():
    parser = argparse.ArgumentParser(description="Selecao acumulada de um canal -> L2")
    parser.add_argument("--channel", required=True, choices=list(chreg.CHANNEL_ORDER))
    parser.add_argument("--paths-config", default=None, help="default: configs/paths.yaml")
    parser.add_argument("--data-pattern", default=None, help="sobrescreve o glob de dado do paths.yaml")
    parser.add_argument("--mc-pattern", default=None, help="sobrescreve o glob de MC do paths.yaml")
    parser.add_argument("--max-files-data", type=int, default=None, help="so os N primeiros arquivos de dado (teste)")
    parser.add_argument("--dalitz-only", action="store_true",
                        help="so refaz o Dalitz dos niveis nao gravados (stage_dalitz_<CH>.yaml) com os bins do "
                             "dalitz.yaml de agora -- nao grava L2 nem relatorios")
    args = parser.parse_args()

    datasets.channel_order(args.paths_config)
    if args.dalitz_only:
        path = run_stage_dalitz_only(args.channel, paths_config=args.paths_config,
                                     results_root=datasets.results_root(args.paths_config))
        print(f"[OK] {args.channel}: Dalitz dos niveis nao gravados = {path}")
        return
    out = run_selection_chain(args.channel, paths_config=args.paths_config,
                              cli_data_pattern=args.data_pattern, cli_mc_pattern=args.mc_pattern,
                              results_root=datasets.results_root(args.paths_config),
                              max_files_data=args.max_files_data)
    print(f"[OK] {args.channel}: L2 dado = {out['data']}\n[OK] {args.channel}: L2 MC   = {out['mc']}")


if __name__ == "__main__":
    main()
