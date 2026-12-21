"""python run.py --config config.yaml --channel KKK --step splot|train|apply|threshold|final|all [--threads N]"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mvasplot import config

STEPS = {"splot": ("mvasplot.splot", "run"), "train": ("mvasplot.mva", "train"), "apply": ("mvasplot.mva", "apply"),
         "threshold": ("mvasplot.threshold", "run"), "final": ("mvasplot.threshold", "final")}


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--channel", required=True)
    ap.add_argument("--step", required=True, choices=list(STEPS) + ["all"])
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    cfg = config.load(a.config)
    if a.threads:
        cfg["n_threads"] = a.threads
    n = str(cfg.get("n_threads", 8))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, n)
    on = config.steps(cfg)
    steps = [s for s in STEPS if on[s]] if a.step == "all" else [a.step]
    import importlib
    for step in steps:
        module, func = STEPS[step]
        print(f"=== {a.channel}: {step}")
        getattr(importlib.import_module(module), func)(cfg, a.channel)


if __name__ == "__main__":
    main()
