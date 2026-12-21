"""Config do fit final (final_fit.yaml) e os caminhos de cada canal."""

import glob
import os
import sys

import yaml

FF_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(FF_DIR, "final_fit.yaml")


def _abs(path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(FF_DIR, path))


def load_global(path=CONFIG):
    with open(path) as f:
        g = yaml.safe_load(f) or {}
    g["final_pipeline_dir"] = _abs(g.get("final_pipeline_dir", "../study_selections/FINAL"))
    if not os.path.isdir(os.path.join(g["final_pipeline_dir"], "utils_selections")):
        raise FileNotFoundError(f"final_fit.yaml: final_pipeline_dir nao encontrado ({g['final_pipeline_dir']})")
    if g["final_pipeline_dir"] not in sys.path:
        sys.path.insert(0, g["final_pipeline_dir"])
    g["config_path"] = path
    return g


def load(channel, g=None):
    g = g or load_global()
    from fits import bmass
    from utils_selections import channels as chreg
    from utils_selections import datasets, masses

    ch = chreg.get(channel).name
    if ch not in [chreg.get(c).name for c in g.get("channels") or []]:
        raise ValueError(f"final_fit.yaml: canal {ch} nao esta em channels")

    def where(pattern):
        p = pattern.replace("{CH}", ch)
        return datasets.expand_data_root(p) if p.startswith(datasets.DATA_ROOT_TOKEN) else _abs(p)

    res = os.path.join(_abs(g.get("results_root", "RESULTS_FINAL_FIT")), ch)
    dirs = {k: os.path.join(res, k) for k in ("mass", "blocks", "charges", "control", "dalitz", "summary")}
    inp = g.get("inputs") or {}
    sim = g.get("simultaneous") or {}
    sim = {k: v for k, v in sim.items() if k != "channels"} | ((sim.get("channels") or {}).get(ch) or {})
    fx = dict(sim.get("fixed") or {})
    fixed = {k: float(v) for k, v in fx.items() if not isinstance(v, dict)}
    fixed |= {k: float(v) for k, v in (fx.get(ch) or {}).items()}
    return {
        "channel": ch, "config_path": g["config_path"], "n_threads": int(g.get("n_threads", 8)),
        "data": where(inp["data"]), "mc": where(inp["mc"]), "tree": inp.get("tree", "DecayTree"),
        "charge_branch": g.get("charge_branch", "B_CHARGE"), "dalitz": bool(g.get("dalitz", True)),
        "signal_mc_weight": bool(g.get("signal_mc_weight", False)), "fit_per_block": bool(g.get("fit_per_block", True)),
        "separate_charges": bool(g.get("separate_charges", True)),
        "per_category": tuple(sim.get("per_category") or ()), "per_charge": tuple(sim.get("per_charge") or ()),
        "per_block": tuple(sim.get("per_block") or ()), "fixed": fixed,
        "extra_float_tails": {chreg.get(k).name: tuple(v or ()) for k, v in (g.get("extra_float_tails") or {}).items()},
        "plot": dict(g.get("plot") or {}), "mass_branch": masses.channel_mass(ch),
        "peak_files": list(bmass.peak_files(ch).values()), "mass_model": bmass.CONFIG,
        "results_dir": res, "dirs": dirs,
        "summary_yaml": os.path.join(dirs["summary"], f"final_fit_{ch}.yaml"),
    }


def files(pattern):
    return sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else ([pattern] if os.path.exists(pattern) else [])


def output_files(cfg):
    """Saidas principais (o que a regra final_fit_<CH> do Snakefile do FINAL declara)."""
    ch, d = cfg["channel"], cfg["dirs"]
    return [cfg["summary_yaml"]] + [os.path.join(d["mass"], f"{n}_{ch}{s}.pdf")
                                    for n in ("FIT_ALL", "FIT_SIMULTANEOUS") for s in ("", "_log")]


def validate(cfg):
    problems = [f"{what}: nenhum arquivo ({p})" for what, p in (("dado", cfg["data"]), ("MC", cfg["mc"])) if not files(p)]
    problems += [f"peaking: nao existe ({p})" for p in cfg["peak_files"] if not os.path.exists(p)]
    if problems:
        raise FileNotFoundError(f"[FINAL_FIT {cfg['channel']}]\n  - " + "\n  - ".join(problems))
