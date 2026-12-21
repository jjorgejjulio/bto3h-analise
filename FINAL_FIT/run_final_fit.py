"""Fit final: python run_final_fit.py --channel <CH|all> [--check] (config: final_fit.yaml)."""

import argparse
import os
import sys

FF_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FF_DIR)

from final_fit import config


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Fit final (todas as cargas e simultaneo B-/B+) do B -> hhh")
    ap.add_argument("--channel", required=True, help="KKK, KPIPI, KPIK, PIPIPI ou all")
    ap.add_argument("--config", default=config.CONFIG)
    ap.add_argument("--check", action="store_true", help="so confere config e entradas")
    a = ap.parse_args()

    g = config.load_global(os.path.abspath(a.config))
    chans = g["channels"] if a.channel.lower() == "all" else [a.channel]
    cfgs = [config.load(ch, g) for ch in chans]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(cfgs[0]["n_threads"]))
    for cfg in cfgs:
        config.validate(cfg)
        print(f"[FINAL_FIT {cfg['channel']}] saidas em {cfg['results_dir']}")
    if a.check:
        return
    from final_fit.run import run_channel
    for cfg in cfgs:
        run_channel(cfg)


if __name__ == "__main__":
    main()
