"""MVA: python mva_pipeline.py --channel <CH> [--step train|apply|threshold|cut|all] [--check] (config: mva.yaml)."""

import argparse
import os
import sys

MVA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MVA_DIR)

from mva import config


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="MVA (BDT: uGB ou XGBoost) do B -> hhh, dirigido por mva.yaml")
    ap.add_argument("--channel", required=True, help="KKK, KPIPI, KPIK ou PIPIPI")
    ap.add_argument("--step", default="all", choices=list(config.STEPS) + ["all"])
    ap.add_argument("--config", default=config.CONFIG)
    ap.add_argument("--check", action="store_true", help="so confere config e entradas")
    ap.add_argument("--replot", nargs="+", choices=["features", "dalitz"], default=None,
                    help="so refaz esses plots com os arquivos que ja existem, sem treinar nem refazer o threshold: "
                         "features = FEATURES_<CH>; dalitz = DALITZ_MVA_RATIO(_1D) e DALITZ_MVA_1D (corte do threshold yaml)")
    a = ap.parse_args()

    cfg = config.load(a.channel, os.path.abspath(a.config))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(cfg["n_threads"]))
    if a.replot:
        from mva import plots, threshold, training
        if "features" in a.replot:
            config.check_inputs(cfg, ["train"])
            df = training.build_sample(cfg)
            plots.features(plots.style(), cfg["channel"], df, cfg["features"], cfg, cfg["dirs"]["train"])
        if "dalitz" in a.replot:
            config.check_inputs(cfg, ["cut"])
            threshold.replot_dalitz_ratio(cfg)
        return
    steps = list(config.STEPS) if a.step == "all" else [a.step]
    config.check_inputs(cfg, steps)
    print(f"[MVA {cfg['channel']}] etapas: {', '.join(steps)} | resultados: {cfg['results_dir']}")
    if a.check:
        return

    from mva import apply, threshold, training
    run = {"train": training.run_training, "apply": apply.run_apply, "threshold": threshold.run_threshold,
           "cut": apply.run_cut}
    for step in steps:
        print(f"\n{'=' * 72}\n[MVA {cfg['channel']}] {step}\n{'=' * 72}")
        run[step](cfg)
    print(f"\n[MVA {cfg['channel']}] concluido: {', '.join(steps)}")


if __name__ == "__main__":
    main()
