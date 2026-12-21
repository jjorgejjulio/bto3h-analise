"""Modelo de massa do B de TODOS os fits de dado (fits/fit_models.yaml) e os peakings de cada canal
(configs/crossfeed/crossfeed.yaml."""

import copy
import os

import yaml

from utils_selections import channels as chreg
from utils_selections import datasets, masses

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_PATH = os.path.join(HERE, "fit_models.yaml")
CROSSFEED_PATH = os.path.join(datasets.FINAL_DIR, "configs", "crossfeed", "crossfeed.yaml")
LEVELS = ("study", "final")
STAGES = ("pid_tight", "splot", "mva_threshold", "final_fit")
OPTION_KEYS = ("free_tails", "free_n", "free_widths", "comb", "peak_shift", "peak_scale", "peak_stretch")


def _load(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def stage_level(stage, path=None, channel=None):
    """Nivel do modelo de uma etapa: channels.<CH>.stage_level.<etapa> (se o canal tiver) > stage_level.<etapa>
    global > L2 (pid_tight) / L3 (resto)."""
    if stage not in STAGES:
        raise ValueError(f"etapa {stage!r} invalida ({STAGES})")
    cfg = _load(path or MODELS_PATH)
    if channel is not None:
        own = ((cfg.get("channels") or {}).get(chreg.get(channel).name) or {}).get("stage_level") or {}
        if stage in own:
            return own[stage]
    return (cfg.get("stage_level") or {}).get(stage, "L2" if stage == "pid_tight" else "L3")


def crossfeed_kind(stage):
    """Amostra de cross-feed de cada etapa: o PID tight ajusta o dado do PID loose (study), o resto o pos-veto (final)."""
    return "study" if stage == "pid_tight" else "final"


def channel_model(channel, stage=None, path=None):
    """{"fit_ranges", "signal_mc_fit_ranges", "widen_bounds", "options", "option_bounds", "range_mev", "level"} do
    canal."""
    cfg = _load(path or MODELS_PATH)
    ch = chreg.get(channel).name
    base, own = cfg.get("defaults") or {}, (cfg.get("channels") or {}).get(ch) or {}
    level = stage_level(stage, path, channel=ch) if stage else None
    lv = ((own.get("levels") or {}).get(level) or {}) if level else {}
    if stage in (own.get("stage_level") or {}) and not lv:
        raise ValueError(f"fits/fit_models.yaml: {ch}.stage_level.{stage} = {level!r}, mas channels.{ch}.levels "
                         f"nao tem {level!r}")
    out = {"level": level}
    for key in ("fit_ranges", "signal_mc_fit_ranges", "option_bounds"):
        out[key] = {k: list(v) for k, v in {**(base.get(key) or {}), **(own.get(key) or {}), **(lv.get(key) or {})}.items()}
    out["widen_bounds"] = list(lv.get("widen_bounds", own.get("widen_bounds", base.get("widen_bounds", ["mu", "lambda"]))))
    opts = dict(lv.get("options") or {})
    unknown = set(opts) - set(OPTION_KEYS)
    if unknown:
        raise ValueError(f"fits/fit_models.yaml: {ch}.levels.{level}.options com chaves desconhecidas {sorted(unknown)}")
    out["options"] = opts
    out["range_mev"] = [float(v) for v in lv["range_mev"]] if lv.get("range_mev") else None
    out["peaks"] = [chreg.get(s).name for s in lv["peaks"]] if lv.get("peaks") is not None else None
    return out


def fit_window_mev(channel, stage, paths_config=None):
    """(lo, hi) do fit em MeV: range_mev do modelo do nivel da etapa, ou paths.yaml mass_windows.fit_mev."""
    r = channel_model(channel, stage)["range_mev"]
    return tuple(r) if r else tuple(datasets.mass_windows(paths_config, channel)["fit"])


def model_fit_ranges(channel, stage):
    """fit_ranges completo para perform_fit / fit simultaneo."""
    m = channel_model(channel, stage)
    fr = {k: list(v) for k, v in m["fit_ranges"].items()}
    fr["widen_bounds"] = list(m["widen_bounds"])
    fr["model"] = dict(m["options"])
    fr["option_bounds"] = {k: list(v) for k, v in m["option_bounds"].items()}
    return fr


def _species_latex(channel):
    c = chreg.get(channel)
    parts = [(r"\bar{p}" if q < 0 else "p") if s == "P" else chreg.LATEX_SPECIES[s] + (" " if s == "PI" else "")
             for s, q in zip(c.species, c.charges)]
    return "".join(parts).strip()


def peaking_configs(channel, level, mass_unit="gev", crossfeed_path=None, paths_config=None, only=None):
    """Um peaking por origem em use_in_fits.<CH>, com range/chute de fit.pairs.<SRC>_<CH> (GeV)."""
    if level not in LEVELS:
        raise ValueError(f"level {level!r} invalido ({LEVELS})")
    xf = _load(crossfeed_path or CROSSFEED_PATH)
    dst = chreg.get(channel).name
    pairs = (xf.get("fit") or {}).get("pairs") or {}
    sources = chreg.ordered((xf.get("use_in_fits") or {}).get(dst) or [])
    if only is not None:
        extra = set(only) - set(sources)
        if extra:
            raise ValueError(f"fits/fit_models.yaml: {dst} peaks {sorted(extra)} fora de crossfeed.yaml use_in_fits.{dst} "
                             f"({sources}) -- a amostra de cross-feed precisa existir")
        sources = [s for s in sources if s in set(only)]
    out = []
    for src in sources:
        spec = pairs.get(f"{src}_{dst}")
        if not spec or spec.get("mass_guess_mev") in (None, "auto"):
            raise ValueError(f"crossfeed.yaml: use_in_fits.{dst} usa {src}, mas fit.pairs.{src}_{dst} nao tem "
                             f"range_mev e mass_guess_mev numericos (o fit do peaking precisa deles)")
        lo, hi = (float(x) / 1e3 for x in spec["range_mev"])
        guess = float(spec["mass_guess_mev"]) / 1e3
        branch = masses.channel_mass(dst) + ("_GEV" if mass_unit == "gev" else "")
        pk = {"label": f"{src.lower()}_to_{dst.lower()}",
              "title": f"Peaking Background MC Fit ({src} -> {dst})",
              "path": datasets.crossfeed_sample_path(src, dst, level, paths_config),
              "branch": branch, "range": [lo, hi], "mass_guess": guess,
              "legend_label": f"${_species_latex(src)} \\to {_species_latex(dst)}$"}
        if spec.get("stats_loc"):
            pk["stats_loc"] = spec["stats_loc"]
        elif guess > 5.279:
            pk["stats_loc"] = "upper right"
        out.append(pk)
    return out


def _fmt(v):
    """Lista de numeros arredondada (comparacao); qualquer outra coisa (ex.: widen_bounds: [mu, lambda]) fica igual."""
    if isinstance(v, (list, tuple)):
        return [round(float(x), 6) if isinstance(x, (int, float)) else x for x in v]
    return v


def apply(target, channel, stage, mass_unit="gev", signal_mc_key="signal_mc_config", log=print, where=""):
    """Sobrepoe em `target` (config de uma etapa, dict) o modelo central do nivel da etapa."""
    m = channel_model(channel, stage)
    changed = []
    fr = dict(target.get("fit_ranges") or {})
    for k, v in model_fit_ranges(channel, stage).items():
        if k in fr and _fmt(fr[k]) != _fmt(v) and not isinstance(v, dict):
            changed.append(f"fit_ranges.{k} {_fmt(fr[k])} -> {v}")
        fr[k] = copy.deepcopy(v)
    target["fit_ranges"] = fr
    if signal_mc_key in target and target[signal_mc_key] is not None:
        smc = dict(target[signal_mc_key])
        sfr = dict(smc.get("fit_ranges") or {})
        for k, v in m["signal_mc_fit_ranges"].items():
            if k in sfr and _fmt(sfr[k]) != _fmt(v):
                changed.append(f"{signal_mc_key}.fit_ranges.{k} {_fmt(sfr[k])} -> {v}")
            sfr[k] = list(v)
        smc["fit_ranges"] = sfr
        target[signal_mc_key] = smc
    old = [pk.get("label") for pk in target.get("peaking_configs") or []]
    new_pk = peaking_configs(channel, crossfeed_kind(stage), mass_unit, only=m["peaks"])
    if [pk["label"] for pk in new_pk] != old:
        changed.append(f"peaking_configs {old} -> {[pk['label'] for pk in new_pk]}")
    target["peaking_configs"] = copy.deepcopy(new_pk)
    if log:
        log(f"[INFO] modelo de massa central (fits/fit_models.yaml) {where or chreg.get(channel).name} "
            f"[{stage}, nivel {m['level']}]: opcoes {m['options'] or 'nenhuma (forma do MC)'}"
            + (f"; trocado: {'; '.join(changed)}" if changed else ""))
    return changed
