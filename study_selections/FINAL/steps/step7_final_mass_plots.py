"""Etapa 7 (opcional, PRESENTATION-ONLY -- roda DEPOIS do veto, ver docstring de utils_selections/plot_final_mass.py
para o que exatamente esta etapa faz e por que)."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import glob
import os

import yaml

from utils_selections import datasets
from utils_selections.common import (
    resolve_mass_branch_data, resolve_luminosity_and_energy, resolve_final_mass_plots_dir,
    resolve_sideband_cut_mev, resolve_sideband_range_mev,
)
from utils_selections.plot_final_mass import (
    load_level_masses, plot_channel_mass_lin_log, plot_channel_mass_sequence, plot_all_channels_mass_linear,
    plot_all_channels_mass_sequence, plot_cutflow_table, plot_dalitz_levels_channel,
    plot_efficiency_table_all_channels, final_mass_dir,
)

DEFAULT_SIGNAL_REGION_MEV = datasets.DEFAULT_SIGNAL_REGION_MEV


def final_mass_channels(paths_config="configs/paths.yaml", config_dir="configs/final_mass"):
    """Canais (na ordem do paths.yaml) com configs/final_mass/final_mass_<CH>.yaml -- modo --combined."""
    return [c for c in datasets.channel_order(paths_config)
            if os.path.exists(os.path.join(config_dir, f"final_mass_{c}.yaml"))]


def load_final_mass_config(config_path, paths_config="configs/paths.yaml"):
    with open(config_path, "r") as f:
        return datasets.remap_config_paths(yaml.safe_load(f), paths_config)


def run_final_mass_channel(channel, config_path=None, cfg=None, results_root=".", paths_config="configs/paths.yaml",
                            also_plot_channel=True):
    """cfg: dict ja carregado (opcional, evita reler o YAML se o chamador -- ex."""
    if cfg is None:
        cfg = load_final_mass_config(config_path, paths_config)
    fm = cfg.get("final_mass")
    if not fm:
        print(f"[INFO] Bloco 'final_mass' ausente no config de {channel}: etapa pulada.")
        return None
    if "mass_range_mev" not in fm:
        raise ValueError(f"configs/final_mass ({channel}): bloco final_mass no formato antigo (GeV, "
                         f"mass_range_gev) -- use mass_range_mev / signal_region_mev (ver final_mass_KKK.yaml)")

    results_root = datasets.results_root(paths_config)
    plots_dir = resolve_final_mass_plots_dir(fm.get("plots_dir"), paths_config)
    lumi_pb, energy_tev = resolve_luminosity_and_energy(paths_config)
    mass_branch = resolve_mass_branch_data(channel, fm.get("mass_branch_data"), paths_config)
    levels = fm["levels"]
    xlim = [float(x) for x in fm["mass_range_mev"]]
    bins = fm.get("bins", 120)
    signal_region_mev = tuple(float(x) for x in fm.get("signal_region_mev", DEFAULT_SIGNAL_REGION_MEV))

    level_masses = load_level_masses(channel, levels, mass_branch, xlim, bins, signal_region_mev,
                                      results_root=results_root, paths_config=paths_config)
    if also_plot_channel:
        root = os.path.join(results_root, plots_dir)
        mass_dir = final_mass_dir(root, "mass")
        plot_channel_mass_lin_log(
            channel, mass_branch, xlim, bins, levels, level_masses,
            output_dir=mass_dir, lumi_pb=lumi_pb, energy_tev=energy_tev,
        )
        plot_channel_mass_sequence(
            channel, xlim, bins, levels, level_masses, output_dir=mass_dir,
            lumi_pb=lumi_pb, energy_tev=energy_tev, extra_overlays=fm.get("extra_overlays"),
        )
        plot_cutflow_table(
            channel, signal_region_mev, levels, level_masses,
            output_dir=final_mass_dir(root, "cutflow"),
        )
        plot_dalitz_levels_channel(channel, levels, results_root, final_mass_dir(root, "dalitz"),
                                   paths_config=paths_config)
    return {
        "channel": channel, "mass_branch": mass_branch, "xlim": xlim, "bins": bins,
        "levels": levels, "level_masses": level_masses, "extra_overlays": fm.get("extra_overlays"),
    }


def run_final_mass_combined(channels=None, config_dir="configs/final_mass", results_root=".",
                             paths_config="configs/paths.yaml"):
    """Modo --combined: recalcula as massas por nivel (contagem, sem gravar dado -- ver load_level_masses) e rele
    cada configs/final_mass/final_mass_<CH>.yaml pra montar o PDF com os 4 canais juntos -- NAO regera o
    MASS_LEVELS_<CH>.pdf de cada canal (also_plot_channel=False, ver run_final_mass_channel."""
    channels = channels or final_mass_channels(paths_config, config_dir)
    results_root = datasets.results_root(paths_config)
    lumi_pb, energy_tev = resolve_luminosity_and_energy(paths_config)
    plots_dir = resolve_final_mass_plots_dir(None, paths_config)

    entries = []
    for channel in channels:
        matches = glob.glob(os.path.join(config_dir, f"final_mass_{channel.upper()}.yaml"))
        if not matches:
            print(f"[AVISO] {config_dir}/final_mass_{channel.upper()}.yaml nao encontrado -- "
                  f"canal {channel} pulado no PDF combinado.")
            continue
        entry = run_final_mass_channel(channel, config_path=matches[0], results_root=results_root,
                                        paths_config=paths_config, also_plot_channel=False)
        if entry:
            entries.append(entry)

    if not entries:
        print("[AVISO] Nenhum canal disponivel -- PDF combinado nao gerado.")
        return None

    mass_dir = final_mass_dir(os.path.join(results_root, plots_dir), "mass")
    plot_all_channels_mass_sequence(entries, output_dir=mass_dir, lumi_pb=lumi_pb, energy_tev=energy_tev)
    return plot_all_channels_mass_linear(entries, output_dir=mass_dir, lumi_pb=lumi_pb, energy_tev=energy_tev)


def run_efficiency_table(channels=None, results_root=".", paths_config="configs/paths.yaml"):
    """Modo --eff-table: EFFICIENCY_TABLE_ALL_CHANNELS.pdf (+ .yaml) na pasta do final_mass, com todo canal que tem
    resumo final no disco (todos os canais, na ordem do paths.yaml)."""
    if channels is None:
        channels = datasets.channel_order(paths_config)
    results_root = datasets.results_root(paths_config)
    plots_dir = resolve_final_mass_plots_dir(None, paths_config)
    return plot_efficiency_table_all_channels(
        channels, results_root=results_root,
        output_dir=final_mass_dir(os.path.join(results_root, plots_dir), "efficiency"),
        sideband_cut_mev=resolve_sideband_cut_mev(None, paths_config),
    )


def main():
    parser = argparse.ArgumentParser(description="Step 7: plots de massa por nivel (sem copia de dados)")
    parser.add_argument("--config", default=None, help="YAML do canal (configs/final_mass/final_mass_<CH>.yaml)")
    parser.add_argument("--combined", action="store_true",
                         help="Gera o PDF combinado (todos os canais, so linear) em vez do PDF por canal")
    parser.add_argument("--eff-table", action="store_true",
                         help="Gera so a tabela de eficiencias de todos os canais (EFFICIENCY_TABLE_ALL_CHANNELS.pdf)")
    parser.add_argument("--paths-config", default="configs/paths.yaml")
    parser.add_argument("--config-dir", default="configs/final_mass",
                         help="So usado com --combined: pasta onde procurar final_mass_<CH>.yaml")
    args = parser.parse_args()

    if args.eff_table:
        run_efficiency_table(paths_config=args.paths_config)
        return
    if args.combined:
        run_final_mass_combined(config_dir=args.config_dir, paths_config=args.paths_config)
        return

    if not args.config:
        parser.error("--config e obrigatorio (a menos que --combined ou --eff-table seja passado)")

    cfg = load_final_mass_config(args.config, args.paths_config)
    channel = cfg["channel"]
    run_final_mass_channel(channel, cfg=cfg, paths_config=args.paths_config)


if __name__ == "__main__":
    main()
