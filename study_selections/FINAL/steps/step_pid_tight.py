"""PID tight: varredura da FOM nas variaveis por traco (P<i>_PID_KPI dos kaons, P<i>_PID_PIK dos pions), mesmo corte
para todos os tracos de uma especie. Grava o registro de selecao efetiva (o L3 sai dele), o resumo e os plots."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os
import types

import numpy as np
import yaml

from utils_selections import channels as chreg
from utils_selections import datasets, effective_selection, parallel
from utils_selections import pid_tight as pt
from utils_selections.common import results_dir

FOLDER = "PID_TIGHT"


def summary_path(channel, results_root=None, paths_config=None):
    base = results_root if results_root is not None else datasets.results_root(paths_config)
    ch = chreg.get(channel).name
    return os.path.join(results_dir(ch, base, FOLDER), f"pid_tight_{ch}.yaml")


def _f(x):
    return float(np.asarray(x))


def _fit_info(F):
    return {"valid": bool(F["valid"]), "chi2_ndf": _f(F["chi2"]), "at_limit": list(F.get("at_limit", []))}


def run(channel, paths_config=None, config=None, results_root=None):
    ch = chreg.get(channel).name
    if chreg.get(ch).tree_group != "hhh":
        raise ValueError(f"{ch}: o estudo de PID tight so existe para os canais hhh")
    setup = pt.Setup(ch, pt.load_config(config), paths_config)
    data, sig, tpl = pt.read_inputs(setup, results_root)

    def fit_job(name):
        return pt.fit_signal_mc(setup, sig) if name is None else pt.fit_template(setup, name, tpl[name])

    fits = parallel.pmap(fit_job, [None] + setup.peaks)
    mcfit, tfit = fits[0], dict(zip(setup.peaks, fits[1:]))
    dfit = pt.fit_data(setup, data, mcfit, tfit)
    r = pt.scan(setup, data, sig, tpl, dfit)
    opt, best, region, rule = pt.choose(setup, r)
    mask = pt.passes(setup, data, opt)
    tight = pt.fit_data(setup, data, mcfit, tfit, mask, dfit["win"])
    R = types.SimpleNamespace(setup=setup, data=data, sig=sig, tpl=tpl, mcfit=mcfit, tfit=tfit, dfit=dfit, scan=r,
                              opt=opt, best=best, region=region, rule=rule, tight_mask=mask, tfit_tight=tight)

    bad = [name for name, F in [("MC de sinal", mcfit), ("dado PID loose", dfit), ("dado PID tight", tight)]
           + [(f"misID {s}", tfit[s]) for s in setup.peaks if tfit[s]["used"]] if not F["valid"] or F["at_limit"]]
    if bad:
        print(f"[AVISO] {ch}: ajuste invalido ou parametro no limite em: {', '.join(bad)}")

    expr = pt.expression(setup, opt)
    cuts = pt.cut_values(setup, opt)
    sb = data["m"] >= setup.sideband[0]
    eff = {"signal_mc_window": _f(r["eff_s"][opt]), "signal_mc_all": _f(pt.passes(setup, sig, opt).mean()),
           "comb_sideband_fit": _f(r["B_comb"][opt] / r["B_comb"][0, 0]),
           "data_sideband_count": _f(pt.passes(setup, {k: v[sb] for k, v in data.items() if k != "q"}, opt).mean()),
           **{f"misid_{s}": _f(r["eff_pk"][s][opt]) for s in dfit["peaks"]}}
    summary = {
        "channel": ch, "expression": expr, "cuts": cuts, "rule": rule, "plateau": setup.plateau(),
        "extra_tight": pt.extra_terms(setup),
        "variables": setup.tight, "max_fom_at": pt.cut_values(setup, best),
        "window_mev": [_f(x) for x in dfit["win"]], "sigma_eff_mev": _f(dfit["sigma_eff"]),
        "fom": {"chosen": _f(r["fom"][opt]), "maximum": _f(r["fom"][best]), "pid_loose": _f(r["fom"][0, 0]),
                "gain": _f(r["fom"][opt] / r["fom"][0, 0]), "comb_only": _f(r["fom_comb"][opt])},
        "efficiency": eff,
        "yields_window": {"S0": _f(dfit["S0"]), "S": _f(r["S"][opt]), "B_comb": _f(r["B_comb"][opt]),
                          "B_misid": _f(r["B_pk"][opt]), "B_misid_over_S": _f(r["B_pk"][opt] / max(_f(r["S"][opt]), 1e-12))},
        "check_tight_fit": {"S_fit": _f(tight["S0"]), "S_predicted": _f(r["S"][opt]), "comb_fit": _f(tight["Bc"]),
                            "comb_predicted": _f(r["B_comb"][opt]), "misid_fit": _f(tight["P"]),
                            "misid_predicted": _f(r["B_pk"][opt])},
        "fits": {"signal_mc": {**_fit_info(mcfit), "sigma_eff_mev": _f(mcfit["sigma_eff"]),
                               "params": {k: _f(v) for k, v in mcfit["v"].items()}},
                 "misid": {s: ({**_fit_info(tfit[s]), "params": {k: _f(v) for k, v in tfit[s]["v"].items()}}
                               if tfit[s]["used"] else {"used": False, "n_mc": _f(tfit[s]["N"])}) for s in setup.peaks},
                 "data_pid_loose": {**_fit_info(dfit), "params": {k: _f(v) for k, v in dfit["v"].items()}},
                 "data_pid_tight": {**_fit_info(tight), "params": {k: _f(v) for k, v in tight["v"].items()}}},
    }
    out = summary_path(ch, results_root, paths_config)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False)

    from utils_selections import plot_pid_tight
    plot_pid_tight.write_all(R, os.path.dirname(out))

    effective_selection.record(ch, "pid_tight", expr, "steps/step_pid_tight.py",
                               {"cuts": cuts, "rule": rule, "summary": os.path.basename(out)}, results_root, paths_config)
    print(f"[PID TIGHT] {ch}: {expr} | eff sinal (MC) {eff['signal_mc_all']:.3f} | FOM {summary['fom']['chosen']:.1f} "
          f"(PID loose {summary['fom']['pid_loose']:.1f})")
    return summary


def main():
    p = argparse.ArgumentParser(description="Estudo de PID tight (FOM 2D/1D nas variaveis por traco)")
    p.add_argument("--channel", required=True)
    p.add_argument("--paths-config", default="configs/paths.yaml")
    p.add_argument("--config", default=pt.CONFIG_PATH)
    a = p.parse_args()
    run(a.channel, a.paths_config, a.config)


if __name__ == "__main__":
    main()
