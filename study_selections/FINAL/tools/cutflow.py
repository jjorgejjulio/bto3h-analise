"""Cut-flow e eficiencias da cadeia inteira (basesel -> ..."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

from utils_selections import channels as chreg
from utils_selections import datasets, file_cutflow


def main():
    ap = argparse.ArgumentParser(description="Cut-flow a partir dos .root de cada etapa")
    ap.add_argument("--channel", nargs="*", choices=list(chreg.CHANNEL_ORDER))
    ap.add_argument("--paths-config", default=None)
    ap.add_argument("--no-sideband", action="store_true")
    a = ap.parse_args()
    rr = datasets.results_root(a.paths_config)
    chans = a.channel or [c for c in datasets.channel_order(a.paths_config)
                          if os.path.exists(datasets.selection_summary_path(c, rr, a.paths_config))]
    if not chans:
        raise SystemExit("nenhum canal com selection_summary -- rode a selecao primeiro")
    for ch in chreg.ordered(chans):
        res, path = file_cutflow.write(ch, a.paths_config, sideband=not a.no_sideband)
        print(file_cutflow.text(res))
        print(f"[OK] {path}\n")


if __name__ == "__main__":
    main()
