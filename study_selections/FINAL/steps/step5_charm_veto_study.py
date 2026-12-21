"""Fits do D0 no L3 de um canal (RESULTS_<CH>/VETO/fit_results_<CH>.yaml, D0_Vetos_<CH>.pdf). As janelas saem de
steps/step_veto_windows.py, com os fits de todos os canais."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


import os
import argparse
import yaml

from utils_selections import datasets, veto_uniform
from utils_selections.common import results_dir


def run_charm_veto_studies(channel, veto_studies, results_root=".", folder_prefix="VETO"):
    """Roda os fits de todos os veto_studies do canal e grava fit_results_<CH>.yaml (SEMPRE -- vazio se nenhum fit
    convergiu) e o painel D0_Vetos_<CH>.pdf. Devolve o caminho do fit_results."""
    from utils_selections.fits_veto import run_resonance_veto_fits, write_veto_fit_outputs

    output_dir = results_dir(channel, results_root, folder_prefix)
    panels, params = {}, {}
    for study in veto_studies:
        name = study.get("name", study.get("resonance_name", "resonance"))
        if study.get("window_from_fit"):
            print(f"[INFO] {name}: window_from_fit ignorado -- no veto uniforme toda variavel listada ja leva a "
                  f"janela da sua classe.")
        if study.get("output_dir") and os.path.normpath(study["output_dir"]) != os.path.normpath(output_dir):
            raise ValueError(f"{name}: output_dir={study['output_dir']!r} -- os fits do veto vao sempre para {output_dir}")
        print(f"\n{'='*25} VETO STUDY: {name} {'='*25}")
        resonance = study.get("resonance_name", "D0")
        fit_params = run_resonance_veto_fits(
            path_pattern=study["path_pattern"], channel=channel, output_dir=output_dir,
            variable_pairs=[tuple(p) for p in study["variable_pairs"]],
            mass_range=tuple(study["mass_range"]), mass_guess=study.get("mass_guess", 1864.84),
            symmetrize=study.get("symmetrize", True),
            tree_name=study.get("tree_name", "DecayTree"), resonance_name=resonance,
            chi2_max=study.get("chi2_max"),
            fit_ranges_by_var=study.get("fit_ranges_by_var"),
            signal_model=study.get("signal_model", "double_gauss"),
            signal_model_by_var=study.get("signal_model_by_var"),
            mu_decimals=int(study.get("mu_decimals", 4)),
            mass_range_by_var=study.get("mass_range_by_var"),
            collect_panels=panels.setdefault(resonance, []),
        )
        for key in fit_params:
            if key in params.setdefault(resonance, {}):
                print(f"[AVISO] {key} fitada em mais de um veto_study -- fica o fit de {name}.")
        params[resonance].update(fit_params)

    for resonance, pnl in panels.items():
        if pnl:
            write_veto_fit_outputs(pnl, params[resonance], channel, output_dir, resonance)
    path = veto_uniform.fit_results_path(channel, results_root)
    merged = {k: v for res in params.values() for k, v in res.items()}
    if not merged:
        print(f"[AVISO] {channel}: nenhum fit convergiu -- {path} sai vazio (o veto uniforme usa os fits dos outros "
              f"canais; com scope: channel este canal fica sem veto definido).")
    with open(path, "w") as f:
        yaml.dump(merged, f, default_flow_style=False)
    return path


def main():
    parser = argparse.ArgumentParser(description="Fits do D0 no L3 de um canal")
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths-config", default=None)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        cfg = datasets.remap_config_paths(yaml.safe_load(f), args.paths_config)
    s5 = cfg["step5_charm_veto_study"]
    run_charm_veto_studies(cfg["channel"], s5.get("veto_studies", []), datasets.results_root(args.paths_config),
                           s5.get("folder_prefix", "VETO"))


if __name__ == "__main__":
    main()
