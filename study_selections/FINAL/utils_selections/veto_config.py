"""Janelas do veto do D0 (configs/veto/veto_windows.yaml), com os fits do D0 de TODOS os canais vetados:

  por classe (D0 verdadeiro / misID): mu medio e sigma_eff medio dos fits bons (veto_uniform.fit_problem)
  janela = [mu - (n_sigma + low_tail_sigma) sigma, mu + n_sigma sigma] com o mu e o sigma medios (n_sigma_channel:
           outro n_sigma so naquele canal; low_tail_sigma cobre a cauda radiativa do D0, do lado de baixo)
  strip: a janela verdadeira vai ate a borda cinematica da reflexao do misID +- strip_pad_sigma_mis x sigma medio do
         misID, do lado da reflexao (dado pela variavel misID do mesmo par); nao vale nos canais de no_strip
  override: uma janela escrita para uma variavel vale no lugar da calculada
"""

import os

import numpy as np
import yaml

from . import channels as chreg
from . import datasets
from . import veto_uniform

SETTINGS_PATH = os.path.join(datasets.FINAL_DIR, "configs", "veto", "veto_windows.yaml")
_ROUND = veto_uniform.ROUND_MEV
_DEFAULTS = {
    "n_sigma": 3.0,
    "n_sigma_channel": {},
    "low_tail_sigma": 0.0,
    "strip_pad_sigma_mis": 1.0,
    "no_strip": [],
    "fit_quality": {"chi2_ndf_max": None, "sigma_eff_mev": [2.0, 15.0], "max_mu_offset_mev": 5.0,
                    "reject_at_limit": True},
    "override": {},
    "check": {"run2_windows_mev": {"true": 30.0, "mis": 60.0}, "b_mass_window_mev": 40.0, "dalitz_bins": 400,
              "zoom_gev2": [2.9, 4.1]},
}


def load_settings(path=None):
    path = path or SETTINGS_PATH
    cfg = {}
    if os.path.exists(path):
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
    unknown = set(cfg) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"{path}: chaves desconhecidas {sorted(unknown)} (validas: {sorted(_DEFAULTS)})")
    out = {k: cfg.get(k) if cfg.get(k) is not None else v for k, v in _DEFAULTS.items()}
    for key in ("check", "fit_quality"):
        out[key] = {**_DEFAULTS[key], **(cfg.get(key) or {})}
    out["check"]["run2_windows_mev"] = {("true" if k is True else str(k)): float(v)
                                        for k, v in out["check"]["run2_windows_mev"].items()}
    out["no_strip"] = [chreg.get(c).name for c in out["no_strip"] or []]
    bad = set(out["override"] or {}) - set(chreg.CHANNEL_ORDER)
    if bad:
        raise ValueError(f"{path}: override com canais desconhecidos {sorted(bad)}")
    out["path"] = path
    return out


def load_override(channel, settings=None):
    ch = chreg.get(channel).name
    s = settings or load_settings()
    out = {}
    for var, win in ((s["override"] or {}).get(ch) or {}).items():
        veto_uniform.parse(var, ch)
        lo, hi = float(win[0]), float(win[1])
        if not (100.0 < lo < hi < 10000.0):
            raise ValueError(f"{s['path']}: override.{ch}.{var} = {win} (MeV, lo < hi)")
        out[var] = (lo, hi)
    return out


def class_means(fits_by_channel, settings=None):
    """({"true": {...}, "mis": {...}}, [uma linha por fit]): media dos mu e dos sigma_eff dos fits bons da classe."""
    s = settings or load_settings()
    rows = []
    for ch, fits in fits_by_channel.items():
        for var, fit in (fits or {}).items():
            why = veto_uniform.fit_problem(fit, s["fit_quality"])
            rows.append({"channel": ch, "variable": var, "class": veto_uniform.vclass(var, ch),
                         "mu_mev": fit.get("mu"), "sigma_eff_mev": fit.get("sigma_eff"),
                         "chi2_ndf": fit.get("chi2_ndf"), "used": why is None, "reason": why or ""})
    out = {}
    for cls in veto_uniform.CLASSES:
        used = [r for r in rows if r["class"] == cls and r["used"]]
        if not used:
            raise ValueError(f"veto do D0: nenhum fit bom da classe {cls} em {sorted(fits_by_channel)} -- "
                             f"{[(r['channel'], r['variable'], r['reason']) for r in rows if r['class'] == cls]}")
        sig = [float(r["sigma_eff_mev"]) for r in used]
        out[cls] = {"mu_mev": float(np.mean([float(r["mu_mev"]) for r in used])), "sigma_mev": float(np.mean(sig)),
                    "spread_mev": float(np.std(sig)), "sigma_range_mev": [min(sig), max(sig)], "n_fits": len(used),
                    "fits": [f"{r['channel']}:{r['variable']}" for r in used]}
    return out, rows


def reflection(channel, var, variables):
    """Lado (+1 acima, -1 abaixo) e borda (MeV) da reflexao do misID no par de `var` (None sem variavel misID)."""
    pair = veto_uniform.parse(var, channel)["pair"]
    partners = [w for w in variables if veto_uniform.vclass(w, channel) == "mis"
                and veto_uniform.parse(w, channel)["pair"] == pair]
    if not partners:
        return None
    edges = [veto_uniform.misid_edge_mev(veto_uniform.parse(w, channel), chreg.D0_MASS_MEV) for w in partners]
    side = 1 if np.mean(edges) > chreg.D0_MASS_MEV else -1
    return {"side": side, "edge_mev": min(edges) if side > 0 else max(edges), "partners": partners}


def effective(channel, variables, means, settings=None):
    """Dicionario gravado em RESULTS_<CH>/VETO/veto_effective_<CH>.yaml (a 'expression' vai para o registro do L4)."""
    ch = chreg.assert_veto_allowed(channel, "veto efetivo").name
    s = settings or load_settings()
    n, pad = float((s["n_sigma_channel"] or {}).get(ch, s["n_sigma"])), float(s["strip_pad_sigma_mis"])
    tail = float(s["low_tail_sigma"])
    strip = ch not in s["no_strip"]
    ov = load_override(ch, s)
    entries = []
    for var in dict.fromkeys(list(variables) + list(ov)):
        info = veto_uniform.parse(var, ch)
        u = means[info["class"]]
        plain = (u["mu_mev"] - (n + tail) * u["sigma_mev"], u["mu_mev"] + n * u["sigma_mev"])
        lo, hi = plain
        e = {"variable": var, "variables": [var], "class": info["class"], "name": f"{info['class']}_D0",
             "pair": "".join(map(str, info["pair"])), "hypothesis": "".join(info["hyp"]),
             "center_mev": round(u["mu_mev"], _ROUND), "sigma_mev": round(u["sigma_mev"], _ROUND),
             "plain_lo_mev": round(plain[0], _ROUND), "plain_hi_mev": round(plain[1], _ROUND), "bridge": None,
             "source": f"media dos fits ({info['class']}) - {n + tail:g} / + {n:g} sigma"}
        r = reflection(ch, var, variables) if info["class"] == "true" and strip else None
        if r:
            reach = r["edge_mev"] + r["side"] * pad * means["mis"]["sigma_mev"]
            side = "up" if r["side"] > 0 else "down"
            lo, hi = (lo, max(hi, reach)) if side == "up" else (min(lo, reach), hi)
            e["bridge"] = {side: {"misid_variables": r["partners"], "edge_mev": round(r["edge_mev"], _ROUND),
                                  "end_mev": round(reach, _ROUND),
                                  "end_from": f"borda cinematica {'+' if side == 'up' else '-'} {pad:g} sigma misID"}}
            e["name"] = "true_D0_strip"
            e["source"] += " + strip"
        if var in ov:
            lo, hi = ov[var]
            e["source"] = "override (configs/veto/veto_windows.yaml)"
        e.update({"lo_mev": round(lo, _ROUND), "hi_mev": round(hi, _ROUND)})
        entries.append(e)
    return {
        "channel": ch, "units": "MeV/c^2", "source": "media dos fits do D0 de todos os canais" + (" + override" if ov else ""),
        "rule": (f"fora de (lo, hi) em TODAS as variaveis; janela = mu medio - {n + tail:g} / + {n:g} sigma_eff medio "
                 f"da classe "
                 + (f"+ strip ate a borda cinematica +- {pad:g} sigma misID" if strip else "(sem strip)")),
        "n_sigma": n, "low_tail_sigma": tail, "strip": strip, "means": means, "entries": entries,
        "expression": veto_uniform.expression(entries), "override": {v: list(w) for v, w in ov.items()},
        "settings_file": s["path"],
    }


def applied_windows(report):
    """{variavel: (lo_mev, hi_mev)} de um veto_effective_<CH>.yaml."""
    out = {}
    for e in (report or {}).get("entries") or []:
        lo, hi = float(e["lo_mev"]), float(e["hi_mev"])
        for var in e.get("variables") or [e.get("variable")]:
            if var:
                out.setdefault(var, (lo, hi))
    return out
