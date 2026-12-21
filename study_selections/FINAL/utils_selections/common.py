"""Helpers compartilhados: tabelas por canal (DERIVADAS do registro unico utils_selections/channels.py -- nao edite
aqui), nomes de massa, caminhos de resultados e resolucao de valores do configs/paths.yaml."""

import ROOT

from . import channels as _chreg
from . import masses as _masses

M_K = _chreg.MASS_MEV["K"]
M_PI = _chreg.MASS_MEV["PI"]
M_P = _chreg.MASS_MEV["P"]
MASS_MAP = dict(_chreg.MASS_MEV)
PID_MAP = dict(_chreg.PDG_ID)
CHANNEL_COMPOSITION = {name: ch.species for name, ch in _chreg.CHANNELS.items()}
CHANNEL_DECAY_LATEX = {name: ch.decay_latex for name, ch in _chreg.CHANNELS.items()}



def get_channel_decay_latex(channel):
    """String LaTeX do modo de decaimento (titulos de plot); canal desconhecido -> nome cru."""
    return CHANNEL_DECAY_LATEX.get(channel.upper(), channel.upper())


def get_mass_branch(channel, is_mc=False):
    """Massa do B na hipotese do canal, em MeV/c^2: a branch NATIVA da tupla (KKK -> B_M_KKK, KPIPI -> B_M_Kpipi,
    KPIK -> B_M_KpiK, PIPIPI -> B_M_pipipi -- utils_selections/masses.py)."""
    return _masses.channel_mass(channel)


def ensure_gev(values):
    """TRANSICAO (a remover): heuristica antiga "maximo > 100 => MeV, divide por 1000", usada so pelos fits que
    AINDA trabalham em GeV (PID tight, veto, MVA threshold, FINAL_FIT)."""
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if arr.size and np.nanmax(np.abs(arr)) > 100:
        return arr / 1000.0
    return arr


def get_tree_name(root_path):
    """Detecta automaticamente o nome da primeira TTree/TDirectory de um arquivo .root (usado quando nao se sabe de
    antemao o nome da tree)."""
    f = ROOT.TFile.Open(root_path)
    name = f.GetListOfKeys().At(0).GetName()
    f.Close()
    return name


def results_dir(channel, results_root=".", *sub):
    """Monta (e cria) o caminho RESULTS_<CH>/<sub...>."""
    import os

    path = os.path.join(results_root, f"RESULTS_{channel.upper()}", *sub)
    os.makedirs(path, exist_ok=True)
    return path


def _load_paths_yaml(paths_config):
    """Le configs/paths.yaml (ou o caminho passado) e devolve o dict completo, ou {} se o arquivo nao existir --
    helper compartilhado por todo mundo que le esse arquivo (data/mc patterns, mass_branch_data,
    sideband_cut_mev), pra nao duplicar o open()+yaml.safe_load() em cada funcao."""
    import os
    import yaml

    if not paths_config or not os.path.exists(paths_config):
        return {}
    with open(paths_config, "r") as f:
        return yaml.safe_load(f) or {}


def _paths_yaml_fallback(paths_config, channel):
    """Le configs/paths.yaml (secao input:) e monta data_pattern/mc_pattern para o canal -- cada canal aponta pro
    seu grupo de entrada (HHH e PPK/PPPI tem diretorios proprios), ver utils_selections/datasets.py."""
    from . import datasets

    settings = datasets.input_settings(channel, paths_config)
    if not settings:
        return None, None
    return settings["data_pattern"], settings["mc_pattern"]


def resolve_mass_branch_data(channel, yaml_value=None, paths_config="configs/paths.yaml"):
    """Variavel de massa do B do canal (sideband dos calculos de eficiencia, fits, plots): a branch NATIVA da tupla
    (utils_selections/masses.py); `yaml_value` (campo mass_branch_data de um YAML de etapa) sobrepoe, e se ele nao for
    uma massa nativa e erro -- o pipeline nao cria variavel de massa."""
    if yaml_value:
        if not _masses.is_native(yaml_value):
            raise ValueError(f"[{channel}] mass_branch_data = {yaml_value!r} nao e uma massa nativa da tupla "
                             f"(B_M_<s1><s2><s3>, ex.: {_masses.channel_mass(channel)})")
        return yaml_value
    return _masses.channel_mass(channel)


def resolve_sideband_cut_mev(yaml_value=None, paths_config="configs/paths.yaml", channel=None):
    """Resolve o limiar (em MeV) da sideband de dados usada em TODOS os calculos de eficiencia (massa > este valor
    -- EfficiencyAnalyzer converte pra GeV sozinho se a branch estiver em GeV, ver process()/_sideband_df()), com
    prioridade valor ja escrito no YAML do canal > configs/paths.yaml (sideband_cut_mev) > default 5500 (o mesmo
    numero que ja estava hardcoded em 3 lugares diferentes."""
    if yaml_value is not None:
        return float(yaml_value)
    from . import datasets
    return datasets.mass_windows(paths_config, channel)["sideband"][0]


def resolve_sideband_range_mev(paths_config="configs/paths.yaml", channel=None):
    """(lo, hi) da sideband de dados (MeV) -- paths.yaml: mass_windows.sideband_mev (ou a do canal)."""
    from . import datasets
    return datasets.mass_windows(paths_config, channel)["sideband"]


def resolve_mass_branch_mc(channel, yaml_value=None, paths_config="configs/paths.yaml"):
    """Igual a resolve_mass_branch_data, para o MC (a tupla de MC tem as mesmas branches nativas)."""
    return resolve_mass_branch_data(channel, yaml_value, paths_config)


def resolve_luminosity_and_energy(paths_config="configs/paths.yaml"):
    """Resolve (integrated_luminosity_pb, center_of_mass_energy_tev) de configs/paths.yaml -- MESMO valor de
    integrated_luminosity_pb ja usado (e citado) em fom_phys_normalization de cada
    configs/pid_tight/fit_<CH>.yaml (429.916 pb^-1), centralizado aqui pra ser reusado pelos plots de final_mass
    (cabecalho dos plots de massa, ver plot_final_mass.py) sem duplicar o numero."""
    paths_cfg = _load_paths_yaml(paths_config)
    from . import datasets
    lumi_pb = float(paths_cfg.get("integrated_luminosity_pb", 429.916)) * datasets.data_fraction(paths_config)
    energy_tev = float(paths_cfg.get("center_of_mass_energy_tev", 13.6))
    return lumi_pb, energy_tev


def resolve_final_mass_plots_dir(yaml_value_plots=None, paths_config="configs/paths.yaml"):
    """Pasta dos PDFs do final_mass: valor do YAML do canal > output.final_mass_plots_dir do configs/paths.yaml >
    "final_mass"."""
    paths_cfg = _load_paths_yaml(paths_config)
    return yaml_value_plots or (paths_cfg.get("output") or {}).get("final_mass_plots_dir") or "final_mass"


def resolve_data_mc_patterns(channel, cli_data_pattern=None, cli_mc_pattern=None,
                              yaml_data_pattern=None, yaml_mc_pattern=None,
                              paths_config="configs/paths.yaml"):
    """Resolve data_pattern/mc_pattern para um canal, com prioridade CLI > valor ja escrito no YAML do canal >
    fallback lido de paths_config (secao input."""
    resolved_data = cli_data_pattern or yaml_data_pattern
    resolved_mc = cli_mc_pattern or yaml_mc_pattern
    if not resolved_data or not resolved_mc:
        fb_data, fb_mc = _paths_yaml_fallback(paths_config, channel)
        resolved_data = resolved_data or fb_data
        resolved_mc = resolved_mc or fb_mc
    if not resolved_data or not resolved_mc:
        raise ValueError(
            f"[{channel}] data_pattern/mc_pattern nao encontrados -- passe "
            f"--data-pattern/--mc-pattern, defina-os no YAML, ou preencha "
            f"{paths_config} (input.channels.{channel.upper()})."
        )
    return resolved_data, resolved_mc
