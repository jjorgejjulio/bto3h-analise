"""Config do MVA (mva.yaml) e os arquivos de entrada/saida de cada canal."""

import os
import sys

import yaml

MVA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(MVA_DIR, "mva.yaml")
STEPS = ("train", "apply", "threshold", "cut")


def _abs(path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(MVA_DIR, path))


def load(channel, path=CONFIG):
    """Config do canal com todos os caminhos resolvidos (o pipeline FINAL entra no sys.path)."""
    with open(path) as f:
        g = yaml.safe_load(f) or {}
    final_dir = _abs(g.get("final_pipeline_dir", "../study_selections/FINAL"))
    if not os.path.isdir(os.path.join(final_dir, "utils_selections")):
        raise FileNotFoundError(f"mva.yaml: final_pipeline_dir nao encontrado ({final_dir})")
    if final_dir not in sys.path:
        sys.path.insert(0, final_dir)
    from fits import bmass
    from utils_selections import channels as chreg
    from utils_selections import datasets, masses

    ch = chreg.get(channel).name
    own = (g.get("channels") or {}).get(ch)
    if own is None:
        raise ValueError(f"mva.yaml: canal {ch} nao esta em channels")
    level = datasets.premva_level(ch)
    samples = {k: list(datasets.input_samples(ch, k)) for k in ("data", "mc")}
    results = os.path.join(_abs(g.get("results_root", "RESULTS_MVA")), ch)
    root = datasets.data_root()
    base = os.path.join(root, ch, "MVA") if root else os.path.join(results, "ROOT")

    def outs(folder, kind, suffix=""):
        return [os.path.join(base, folder, f"l5_{kind}_{ch}{suffix}{'__' + s if s else ''}.root") for s in samples[kind]]

    dirs = {k: os.path.join(results, k.upper()) for k in ("train", "apply", "threshold", "final")}
    dirs["models"] = os.path.join(dirs["train"], "models")
    feats = g["features"]
    background = dict(g.get("background") or {})
    if own.get("background_min_mev") is not None:
        background["min_mev"] = float(own["background_min_mev"])
    sw_mode = str(g.get("signal_weights", "splot")).lower()
    if sw_mode not in ("splot", "none"):
        raise ValueError(f"mva.yaml: signal_weights = {sw_mode!r} (splot ou none)")
    clf = str(g.get("classifier", "xgboost")).lower()
    if clf not in ("ugb", "xgboost"):
        raise ValueError(f"mva.yaml: classifier = {clf!r} (ugb ou xgboost)")
    fom = str((g.get("threshold") or {}).get("fom", "sideband")).lower()
    if fom not in ("fit", "sideband"):
        raise ValueError(f"mva.yaml: threshold.fom = {fom!r} (fit ou sideband)")
    return {
        "signal_weights": sw_mode,
        "mc_weights": ([datasets.splot_weights_path(ch, None, s, "mc_weights") for s in samples["mc"]]
                       if sw_mode == "splot" else []),
        "channel": ch, "level": level, "config_path": path, "final_dir": final_dir, "samples": samples,
        "sideband_mev": own.get("sideband_mev"),
        "n_threads": int(g.get("n_threads", 8)),
        "features": list(feats), "feature_cfg": {k: (v or {}) for k, v in feats.items()},
        "background": background, "kfold": int(g.get("kfold", 5)),
        "validation_fraction": float(g.get("validation_fraction", 0.2)),
        "classifier": clf, "ugb": dict(g.get("ugb") or {}), "xgboost": dict(g.get("xgboost") or {}),
        "shap": dict(g.get("shap") or {}),
        "train_weight_cap": g.get("train_weight_cap"), "threshold": dict(g.get("threshold") or {}),
        "score_branch": g.get("score_branch", "XGB_PROB"),
        "cut": None if own.get("cut") is None else float(own["cut"]),
        "mass_branch": masses.channel_mass(ch), "tree": "DecayTree",
        "inputs": {k: datasets.dataset_files(ch, level, k) for k in ("data", "mc")},
        "apply": {k: outs("APPLY", k) for k in ("data", "mc")},
        "final": {k: outs("FINAL", k, "_mvacut") for k in ("data", "mc")},
        "peak_files": list(bmass.peak_files(ch).values()), "mass_model": bmass.CONFIG,
        "dirs": dirs, "results_dir": results,
        "model_meta": os.path.join(dirs["models"], "model_meta.yaml"),
        "threshold_yaml": os.path.join(dirs["threshold"], f"threshold_{ch}.yaml"),
        "cut_report": os.path.join(dirs["final"], f"mva_cut_{ch}.yaml"),
    }


def io(cfg):
    """{"inputs", "outputs"} de todas as etapas juntas (o que a regra mva_<CH> do Snakefile do FINAL declara)."""
    ins = (cfg["inputs"]["data"] + cfg["inputs"]["mc"] + cfg["mc_weights"] + cfg["peak_files"]
           + [cfg["mass_model"], cfg["config_path"]])
    outs = ([cfg["model_meta"], cfg["threshold_yaml"], cfg["cut_report"]] + cfg["apply"]["data"] + cfg["apply"]["mc"]
            + cfg["final"]["data"] + cfg["final"]["mc"])
    return {"inputs": ins, "outputs": outs}


def read_mc_weights(cfg, n_rows):
    """w_mc do sPlot de todos os arquivos de MC do L4, na ordem das linhas (None se signal_weights: none)."""
    if not cfg["mc_weights"]:
        return None
    import numpy as np
    import uproot
    parts = []
    for f_mc, f_w in zip(cfg["inputs"]["mc"], cfg["mc_weights"]):
        with uproot.open(f_w) as fw, uproot.open(f_mc) as fm:
            n_w, n_m = fw["DecayTree"].num_entries, fm[cfg["tree"]].num_entries
            if n_w != n_m:
                raise RuntimeError(f"{f_w}: {n_w} pesos x {n_m} candidatos em {f_mc} -- rode o sPlot de novo")
            parts.append(fw["DecayTree"]["w_mc"].array(library="np").astype(float))
    w = np.concatenate(parts)
    if len(w) != n_rows:
        raise RuntimeError(f"w_mc: {len(w)} pesos x {n_rows} candidatos do MC")
    return w


def check_inputs(cfg, steps):
    """Arquivos que as etapas pedidas leem e nenhuma etapa pedida produz -- tem que existir."""
    need = []
    if "train" in steps or "apply" in steps:
        need += cfg["inputs"]["data"] + cfg["inputs"]["mc"] + cfg["mc_weights"]
    if "apply" in steps and "train" not in steps:
        need.append(cfg["model_meta"])
    if "threshold" in steps:
        need += cfg["peak_files"] + ([] if "apply" in steps else cfg["apply"]["data"] + cfg["apply"]["mc"])
    if "cut" in steps:
        need += [] if "apply" in steps else cfg["apply"]["data"] + cfg["apply"]["mc"]
        if cfg["cut"] is None and "threshold" not in steps:
            need.append(cfg["threshold_yaml"])
    missing = [f for f in need if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"[MVA {cfg['channel']}] faltam arquivos para {list(steps)}:\n  " + "\n  ".join(missing))
