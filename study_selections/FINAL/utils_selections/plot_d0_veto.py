"""Visualizacao (SOMENTE diagnostico -- nunca escreve/filtra nenhum arquivo usado pelo resto do pipeline) das
distribuicoes de massa do D0 usadas no veto de ressonancia (step5_charm_veto_study.py/fits_veto.py), em 2
momentos."""

import glob
import os

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import ROOT
import yaml

try:
    import mplhep as hep
    _HAS_MPLHEP = True
except ImportError:
    _HAS_MPLHEP = False

from . import channels as _chreg
from . import datasets
from . import masses as _masses
from .common import (ensure_gev, get_tree_name, results_dir, CHANNEL_COMPOSITION, MASS_MAP,
                     resolve_mass_branch_data)
from .plotting import grid_header
from .plot_final_mass import LEVEL_COLORS, LEVEL_LINESTYLES, _mass_xlabel

D0_MASS_GEV = 1.86484
D0_ZOOM_RANGE = (1.3, 2.1)
B0_MASS_GEV = 5.27966
B0_ZOOM_RANGE = (5.05, 5.45)
B_MASS_ZOOM_RANGE = (5.0, 5.6)
NBINS = 100
SHOW_VETO_WINDOW = True
NORMALIZE = False
D0_PLOTS_CONFIG = "configs/veto/d0_veto_plots.yaml"
VETOED_PEAK_FRAC = 0.5
FIGSIZE_PANEL = (12, 10.5)
FIGSIZE_BIG = (26, 16)
COLORS = {
    "pre_pid": "#000000", "post_pid": "#7d3c98",
    "before": "#000000", "after": "#1f4fd8",
    "d0_line": "#000000", "veto_band": "#CD0000",
    "vetoed_true": "#CD0000", "vetoed_misid": "#E36C0A", "before_bmass": "#000000",
    "vetoed_misid_bars": "#A04000",
}
LINEWIDTH = 4.0
FONT = {"title": 66, "label": 60, "tick": 52, "legend": 50}

_mplhep_style_tried = False


def _apply_hep_style():
    """mplhep/estilo LHCb, so na primeira chamada (idempotente)."""
    global _mplhep_style_tried
    if _mplhep_style_tried:
        return
    _mplhep_style_tried = True
    if not _HAS_MPLHEP:
        print("[AVISO] mplhep nao instalado -- plots de D0 veto usarao o estilo matplotlib padrao "
              "(pip install mplhep pra ativar o estilo LHCb).")
        return
    for style_name in ("LHCb2", "LHCb"):
        style = getattr(hep.style, style_name, None)
        if style is not None:
            plt.style.use(style)
            print(f"[INFO] Estilo mplhep.style.{style_name} aplicado aos plots de D0 veto.")
            return
    print("[AVISO] mplhep instalado mas sem estilo LHCb/LHCb2 nesta versao -- usando o padrao do matplotlib.")


def get_d0_veto_combinations(channel, veto_config_path=None):
    """Devolve lista de dicts, um por PAR de D0 relevante pro canal, na ORDEM em que aparecem em
    configs/veto/veto_<CH>.yaml (a mesma lista que step5_charm_veto_study.py usa pra rodar os fits de verdade --
    comentarios/linhas desligadas no YAML nunca aparecem aqui, porque nem chegam a ser carregados pelo
    yaml.safe_load)."""
    veto_config_path = veto_config_path or f"configs/veto/veto_{channel.upper()}.yaml"
    if not os.path.exists(veto_config_path):
        print(f"[INFO] {veto_config_path} nao existe -- canal '{channel}' sem veto de D0 configurado, "
              f"nada pra plotar.")
        return []
    with open(veto_config_path) as f:
        cfg = yaml.safe_load(f) or {}
    studies = cfg.get("step5_charm_veto_study", {}).get("veto_studies", [])
    combos = []
    for study in studies:
        for pair in study.get("variable_pairs", []):
            v1, v2 = pair[0], pair[1]
            skip = pair[2] if len(pair) > 2 else None
            combos.append({"v1": v1, "v2": v2, "skip": skip})
    return combos


def _resolve_plot_range(channel, veto_config_path=None):
    """Le "plot_range_gev" de configs/veto/veto_<CH>.yaml (dentro de step5_charm_veto_study) -- o
    range fixo da janela de zoom do D0 agora e configuravel por canal em vez de hardcoded (D0_ZOOM_RANGE continua
    sendo o fallback pra quem nao setar nada)."""
    veto_config_path = veto_config_path or f"configs/veto/veto_{channel.upper()}.yaml"
    if not os.path.exists(veto_config_path):
        return D0_ZOOM_RANGE
    with open(veto_config_path) as f:
        cfg = yaml.safe_load(f) or {}
    rng = cfg.get("step5_charm_veto_study", {}).get("plot_range_gev")
    if rng is None:
        return D0_ZOOM_RANGE
    return (float(rng[0]), float(rng[1]))


def _variables_from_combos(combos):
    """v1 e v2 de cada par, na ordem de aparicao, sem repetir -- CADA UM vira 1 painel."""
    variables = []
    for c in combos:
        for v in (c["v1"], c["v2"]):
            if v not in variables:
                variables.append(v)
    return variables


_SPECIES_LATEX = {"K": "K", "PI": r"\pi", "P": "p"}
_M_INDEX_POSITIONS = {"12": (1, 2), "13": (1, 3), "23": (2, 3)}


def _mass_var_species(branch, channel):
    """Massa NATIVA de dois corpos -> (indice do par, hipotese de 3 especies do canal com as do par trocadas):
    "B_M13_Kpi" no KKK -> ("13", ("K", "K", "PI")). (None, None) se o nome nao e dois corpos nativo."""
    try:
        v = _masses.variable_info(branch, channel)
    except (ValueError, KeyError):
        return None, None
    return "".join(str(k) for k in v["pair"]), v["hyp"]


def _mass_label_latex(branch, channel):
    """Rotulo fisico em LaTeX pro eixo/titulo (ex."""
    m_index, species = _mass_var_species(branch, channel)
    if species is None:
        return branch
    true_species = CHANNEL_COMPOSITION.get(channel.upper()) or species
    parts = []
    for pos in _M_INDEX_POSITIONS[m_index]:
        hyp, true = species[pos - 1], true_species[pos - 1]
        hyp_tex = _SPECIES_LATEX.get(hyp, hyp)
        if hyp == true:
            parts.append(hyp_tex)
        else:
            parts.append(rf"{_SPECIES_LATEX.get(true, true)} \rightarrow {hyp_tex}")
    return rf"$m_{{{m_index}}}({parts[0]},\,{parts[1]})$"


def _load_mass_arrays(path_pattern, branches, channel=None):
    """Le so as colunas pedidas de um (ou varios, via glob) arquivo .root, devolve dict {branch."""
    if not path_pattern:
        return None
    files = glob.glob(path_pattern)
    if not files:
        return None
    tree = get_tree_name(files[0])
    rdf = ROOT.RDataFrame(tree, files)
    cols = {str(c) for c in rdf.GetColumnNames()}
    present = [b for b in dict.fromkeys(branches) if b in cols]
    for b in branches:
        if b not in cols:
            print(f"[AVISO] Branch '{b}' nao encontrada em {path_pattern} -- painel dela ficara vazio.")
    if not present:
        return {}
    raw = rdf.AsNumpy(present)
    return {b: ensure_gev(raw[b]) for b in present}


def _make_grid_axes(n, figsize_panel=FIGSIZE_PANEL, n_cols=None):
    if n <= 0:
        return None, []
    if n_cols:
        n_rows = int(np.ceil(n / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                                  figsize=(figsize_panel[0] * n_cols, figsize_panel[1] * n_rows))
        axes_flat = list(axes.flatten())
        for j in range(n, len(axes_flat)):
            fig.delaxes(axes_flat[j])
        return fig, axes_flat[:n]
    if n == 1:
        fig, ax = plt.subplots(figsize=figsize_panel)
        return fig, [ax]
    if n == 2:
        fig, axes = plt.subplots(1, 2, figsize=(figsize_panel[0] * 2, figsize_panel[1]))
        return fig, list(np.atleast_1d(axes))
    if n == 3:
        fig = plt.figure(figsize=(figsize_panel[0] * 2, figsize_panel[1] * 2))
        gs = fig.add_gridspec(2, 2)
        return fig, [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    n_cols = min(3, int(np.ceil(np.sqrt(n))))
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize_panel[0] * n_cols, figsize_panel[1] * n_rows),
                              squeeze=False)
    axes_flat = list(axes.flatten())
    for j in range(n, len(axes_flat)):
        fig.delaxes(axes_flat[j])
    return fig, axes_flat[:n]


def _style_panel(ax, var, channel, xrange, normalize,
                  ref_mass_gev=D0_MASS_GEV, ref_label=r"$m_{D^0}$"):
    ax.axvline(ref_mass_gev, color=COLORS["d0_line"], ls="--", lw=3.0, label=ref_label, zorder=5)
    ax.set_xlim(xrange)
    ax.set_xlabel(_mass_label_latex(var, channel) + r" [GeV/$c^2$]", fontsize=FONT["label"])
    ax.set_ylabel("Candidates" if not normalize else "Normalized", fontsize=FONT["label"])
    ax.tick_params(axis="both", which="major", labelsize=FONT["tick"])
    ax.locator_params(axis="both", nbins=5)


_LEGEND_SIDE_FRAC = 0.35
_BOX_GAP = 0.03


def _step_points(edges, heights):
    """(x, y) do contorno em degrau de um histograma -- da a altura em qualquer x, inclusive num bin so parcialmente
    sob a legenda."""
    return np.repeat(edges, 2)[1:-1], np.repeat(np.asarray(heights, dtype=float), 2)


def _curves_max(curves, x_lo, x_hi):
    """Maior y das curvas [(x, y)] com x em [x_lo, x_hi]; None se nenhum ponto cair la."""
    top = None
    for x, y in curves:
        sel = (x >= x_lo) & (x <= x_hi)
        if np.any(sel):
            m = float(np.nanmax(y[sel]))
            top = m if top is None else max(top, m)
    return top


def _add_legend(ax, curves, xrange, **legend_kw):
    """Legenda no canto de cima do lado onde as curvas sao mais baixas (maximo nos 35% da esquerda x 35% da
    direita)."""
    lo, hi = xrange
    span = (hi - lo) * _LEGEND_SIDE_FRAC
    left = _curves_max(curves, lo, lo + span) or 0.0
    right = _curves_max(curves, hi - span, hi) or 0.0
    kw = dict(fontsize=FONT["legend"], frameon=True, facecolor="white", framealpha=0.85, edgecolor="none",
              handlelength=1.4, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.4)
    kw.update(legend_kw)
    return ax.legend(loc="upper right" if right <= left else "upper left", **kw)


def raise_ceiling_under(fig, panels, gap=_BOX_GAP, hgap=0.01):
    """Sobe o teto do eixo y de cada painel ate as curvas passarem por baixo das caixas do topo (legenda, caixa de
    texto do fit)."""
    fig.canvas.draw()
    for ax, boxes, curves in panels:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        needed = y1
        for box in boxes:
            if box is None:
                continue
            patch = box.get_bbox_patch() if hasattr(box, "get_bbox_patch") else None
            ext = (patch or box).get_window_extent().transformed(ax.transAxes.inverted())
            under = _curves_max(curves, x0 + (ext.x0 - hgap) * (x1 - x0), x0 + (ext.x1 + hgap) * (x1 - x0))
            limit = ext.y0 - gap
            if under is None or under <= y0 or limit <= 0.15:
                continue
            needed = max(needed, y0 + (under - y0) / limit)
        if needed > y1:
            ax.set_ylim(y0, needed)


def plot_d0_distributions_pre_post_pidcut(channel, pre_pid_path_pattern, post_pid_path_pattern,
                                           veto_config_path=None, output_dir=None,
                                           normalize=True, nbins=NBINS,
                                           pre_label="Pre-PID", post_label="PID"):
    """So leitura/plot -- nunca altera pre_pid_path_pattern/post_pid_path_pattern nem gera nenhum arquivo de dados
    novo."""
    channel_upper = channel.upper()
    combos = get_d0_veto_combinations(channel, veto_config_path)
    if not combos:
        return None
    variables = _variables_from_combos(combos)

    pre_data = _load_mass_arrays(pre_pid_path_pattern, variables, channel=channel)
    post_data = _load_mass_arrays(post_pid_path_pattern, variables, channel=channel)
    if pre_data is None:
        print(f"[AVISO] Dado pre-PID nao encontrado ({pre_pid_path_pattern}) -- pulando PDF "
              f"pre-vs-post PID cut do canal {channel_upper}.")
        return None
    if post_data is None:
        print(f"[AVISO] Dado pos-PID nao encontrado ({post_pid_path_pattern}) -- pulando PDF "
              f"pre-vs-post PID cut do canal {channel_upper}.")
        return None

    _apply_hep_style()
    out_dir = output_dir or results_dir(channel, ".", "PID_TIGHT")
    os.makedirs(out_dir, exist_ok=True)
    xrange = _resolve_plot_range(channel, veto_config_path)

    fig, axes = _make_grid_axes(len(variables))
    panels = []
    for ax, var in zip(axes, variables):
        d_pre, d_post = pre_data.get(var), post_data.get(var)
        curves = []
        if d_pre is not None and len(d_pre):
            h, edges, _ = ax.hist(d_pre, bins=nbins, range=xrange, histtype="step", lw=LINEWIDTH,
                                   color=COLORS["pre_pid"], density=normalize, label=pre_label)
            curves.append(_step_points(edges, h))
        if d_post is not None and len(d_post):
            h, edges, _ = ax.hist(d_post, bins=nbins, range=xrange, histtype="step", lw=LINEWIDTH,
                                   color=COLORS["post_pid"], density=normalize, label=post_label)
            curves.append(_step_points(edges, h))
        _style_panel(ax, var, channel, xrange, normalize)
        panels.append((ax, [_add_legend(ax, curves, xrange)], curves))

    grid_header(fig, channel_upper, fontsize=FONT["legend"])
    fig.tight_layout()
    raise_ceiling_under(fig, panels)
    out_path = os.path.join(out_dir, f"D0_veto_distributions_{channel_upper}_prePID_vs_postPID.pdf")
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[SUCCESS] PDF (Pre PID cut vs Post PID cut, D0 reflections) salvo em: {out_path}")
    return out_path


def _panels_and_veto_windows(channel, path_pattern, veto_config_path=None, fit_results_path=None):
    """(variables, windows, n_sigma) -- a base COMUM dos PDFs 2 e 3."""
    alias_of, variables = _twobody_panel_map(channel, path_pattern)
    combos = get_d0_veto_combinations(channel, veto_config_path)
    raw_windows, n_sigma = _resolve_veto_windows(channel, combos, veto_config_path, fit_results_path)

    windows, veto_via = {}, {}
    for var, window in raw_windows.items():
        panel = alias_of.get(var)
        if panel is None:
            print(f"[AVISO] {var} leva veto mas nao existe como coluna de dois corpos no arquivo -- "
                  f"faixa vermelha nao sera desenhada pra ele.")
            continue
        if panel in windows:
            if windows[panel] != window:
                print(f"[AVISO] {panel}: 2 branches identicos levam veto com janelas diferentes "
                      f"({veto_via[panel]} e {var}) -- desenhando a do primeiro.")
            continue
        windows[panel] = window
        veto_via[panel] = var
    return variables, windows, n_sigma


def plot_d0_distributions_before_after_veto(channel, l3_path_pattern, veto_config_path=None,
                                             l4_path_pattern=None, fit_results_path=None,
                                             output_dir=None, normalize=NORMALIZE, nbins=NBINS,
                                             show_veto_window=SHOW_VETO_WINDOW):
    """Antes vs depois do veto de D0, em TODAS as combinacoes de dois corpos do arquivo -- os
    MESMOS paineis do PDF 3, nao mais so as variaveis que aparecem em variable_pairs."""
    channel_upper = channel.upper()
    variables, windows, n_sigma = _panels_and_veto_windows(
        channel, l3_path_pattern, veto_config_path, fit_results_path)
    if not variables:
        return None

    out_dir_default = results_dir(channel, ".", "VETO")

    l3_data = _load_mass_arrays(l3_path_pattern, variables, channel=channel)
    if not l3_data:
        print(f"[AVISO] L3 nao encontrado ({l3_path_pattern}) -- pulando PDF before/after do canal {channel_upper}.")
        return None

    if l4_path_pattern is None:
        l4_path_pattern = datasets.dataset_path(channel, "L4", "data")
    l4_data = _load_mass_arrays(l4_path_pattern, variables, channel=channel)

    if l4_data:
        after_source = "data"
        after_mask = None
    else:
        after_source = "computed in-memory, same formula as the veto step"
        after_mask = None
        for var, (lo, hi) in windows.items():
            values = l3_data.get(var)
            if values is None:
                continue
            keep = (values < lo) | (values > hi)
            after_mask = keep if after_mask is None else (after_mask & keep)
        if after_mask is None:
            print(f"[AVISO] Sem L4 e sem nenhuma janela de veto pro canal {channel_upper} -- o PDF "
                  f"before/after sai so com o 'before' (rode o step5 pra ter mu/sigma_eff reais).")

    _apply_hep_style()
    out_dir = output_dir or out_dir_default
    os.makedirs(out_dir, exist_ok=True)
    xrange = _resolve_plot_range(channel, veto_config_path)

    fig, axes = _make_grid_axes(len(variables), n_cols=_twobody_ncols(variables, channel))
    panels = []
    for ax, var in zip(axes, variables):
        d_before = l3_data.get(var)
        if d_before is None or not len(d_before):
            continue

        if l4_data:
            d_after = l4_data.get(var)
        elif after_mask is not None:
            d_after = d_before[after_mask]
        else:
            d_after = None

        h, edges, _ = ax.hist(d_before, bins=nbins, range=xrange, histtype="step", lw=LINEWIDTH,
                               color=COLORS["before"], density=normalize, label="Before")
        curves = [_step_points(edges, h)]
        if d_after is not None and len(d_after):
            h, edges, _ = ax.hist(d_after, bins=nbins, range=xrange, histtype="step", lw=LINEWIDTH,
                                   color=COLORS["after"], density=normalize, label="After")
            curves.append(_step_points(edges, h))
        window = windows.get(var)
        if show_veto_window and window is not None:
            ax.axvspan(*window, color=COLORS["veto_band"], alpha=0.12, zorder=1, label="Veto")
        _style_panel(ax, var, channel, xrange, normalize)
        panels.append((ax, [_add_legend(ax, curves, xrange)], curves))

    n_veto = sum(1 for v in variables if v in windows)
    print(f"[INFO] {channel_upper}: before/after do veto -- {len(variables)} combinacoes, {n_veto} com veto "
          f"(janela aplicada, com a ponte); 'after' = {after_source}.")
    grid_header(fig, channel_upper, fontsize=FONT["legend"])
    fig.tight_layout()
    raise_ceiling_under(fig, panels)
    out_path = os.path.join(out_dir, f"D0_veto_distributions_{channel_upper}_before_after.pdf")
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[SUCCESS] PDF (before/after D0 veto) salvo em: {out_path}")
    return out_path


_M_INDEX_ORDER = ("13", "23")

_TWOBODY_SPECIES = ("K", "PI")


def _twobody_keys(channel, m_index):
    """TODAS as combinacoes (m_index, especie_i, especie_j) de um par de tracks, na ordem dos paineis."""
    comp = CHANNEL_COMPOSITION[channel.upper()]
    species = list(_TWOBODY_SPECIES) + [s for s in comp if s not in _TWOBODY_SPECIES]
    i, j = _M_INDEX_POSITIONS[m_index]
    keys = [(m_index, comp[i - 1], comp[j - 1])]
    for s_i in species:
        for s_j in species:
            if (m_index, s_i, s_j) not in keys:
                keys.append((m_index, s_i, s_j))
    return keys


def _twobody_branch(key):
    """Branch NATIVA da combinacao (m_index, especie_i, especie_j): ("13", "K", "PI") -> B_M13_Kpi."""
    m_index, s_i, s_j = key
    return _masses.two_body(_M_INDEX_POSITIONS[m_index], (s_i, s_j))


def _twobody_ncols(variables, channel):
    """Colunas da grade dos paineis de dois corpos."""
    counts = {}
    for v in variables:
        m_index, _ = _mass_var_species(v, channel)
        counts[m_index] = counts.get(m_index, 0) + 1
    sizes = set(counts.values())
    if len(counts) > 1 and len(sizes) == 1 and next(iter(sizes)) <= 4:
        return next(iter(sizes))
    return None


def _panel_order(channel, config_path=None):
    """panel_order.<CH> de configs/veto/d0_veto_plots.yaml."""
    config_path = config_path or D0_PLOTS_CONFIG
    if not os.path.exists(config_path):
        return None
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}
    order = (cfg.get("panel_order") or {}).get(channel.upper())
    if order not in (None, "misid"):
        print(f"[AVISO] {config_path}: panel_order.{channel.upper()} = {order!r} desconhecido "
              f"(opcoes: misid) -- ordem de sempre.")
        return None
    return order


def _misid_count(channel, key):
    """Quantas das 2 tracks da combinacao (m_index, especie_i, especie_j) estao sob hipotese de massa diferente da
    especie verdadeira do canal (CHANNEL_COMPOSITION)."""
    m_index, s_i, s_j = key
    comp = CHANNEL_COMPOSITION[channel.upper()]
    i, j = _M_INDEX_POSITIONS[m_index]
    return int(s_i != comp[i - 1]) + int(s_j != comp[j - 1])


def _list_columns(path_pattern):
    """Nomes das colunas do primeiro arquivo que casar com o padrao (so metadata -- nao carrega evento nenhum)."""
    if not path_pattern:
        return []
    files = glob.glob(path_pattern)
    if not files:
        return []
    rdf = ROOT.RDataFrame(get_tree_name(files[0]), files[0])
    return [str(c) for c in rdf.GetColumnNames()]


def get_all_twobody_variables(channel, path_pattern):
    """UM painel por combinacao (M13/M23) x (especie da track i, especie da track j) -- TODAS, nao so as que existem
    no arquivo."""
    return _twobody_panel_map(channel, path_pattern)[1]


def _twobody_panel_map(channel, path_pattern):
    """(alias_of, ordered): `ordered` = um branch NATIVO por painel (todas as combinacoes M13/M23 x especies) e
    `alias_of` mapeia cada branch pra ele mesmo. Falta alguma branch no arquivo = erro (o pipeline nao calcula massa)."""
    channel_upper = channel.upper()
    cols = set(_list_columns(path_pattern))
    if not cols:
        print(f"[AVISO] Nenhum arquivo casou com '{path_pattern}' -- sem variaveis de dois corpos "
              f"pra varrer no canal {channel_upper}.")
        return {}, []
    order = _panel_order(channel_upper)
    ordered, alias_of = [], {}
    for m_index in _M_INDEX_ORDER:
        keys = _twobody_keys(channel_upper, m_index) if channel_upper in CHANNEL_COMPOSITION else []
        if order == "misid" and channel_upper in CHANNEL_COMPOSITION:
            keys.sort(key=lambda k: _misid_count(channel_upper, k))
        for key in keys:
            col = _twobody_branch(key)
            if col not in cols:
                raise KeyError(f"{channel_upper}: massa nativa {col} ausente em {path_pattern} -- precisa estar na tupla "
                               f"e nos .root gravados (paths.yaml: selection.output_columns)")
            alias_of[col] = col
            ordered.append(col)
    print(f"[INFO] {channel_upper}: {len(ordered)} combinacoes de dois corpos -> {', '.join(ordered)}")
    return alias_of, ordered


def _resolve_d0cfg_range(channel, veto_config_path, key, default):
    """Range (GeV) OPCIONAL lido de d0_veto_plots.<key> em configs/veto/veto_<CH>.yaml (o mesmo bloco de
    normalize/nbins/ show_veto_window)."""
    veto_config_path = veto_config_path or f"configs/veto/veto_{channel.upper()}.yaml"
    if not os.path.exists(veto_config_path):
        return default
    with open(veto_config_path) as f:
        cfg = yaml.safe_load(f) or {}
    rng = (cfg.get("d0_veto_plots") or {}).get(key)
    if rng is None:
        return default
    return (float(rng[0]), float(rng[1]))


def _applied_veto_windows(channel):
    """({variavel: (lo, hi)}, n_sigma) das janelas que o veto APLICOU, de
    RESULTS_<CH>/VETO/final_veto_cuts_<CH>.yaml."""
    channel_upper = channel.upper()
    path = os.path.join(results_dir(channel, ".", "VETO"), f"veto_effective_{channel_upper}.yaml")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        report = yaml.safe_load(f) or {}
    from .veto_config import applied_windows
    windows = {var: (lo / 1000.0, hi / 1000.0) for var, (lo, hi) in applied_windows(report).items()}
    if not windows:
        return None
    return windows, float(report.get("n_sigma") or 3.0)


def _resolve_veto_windows(channel, combos, veto_config_path=None, fit_results_path=None):
    """({variavel: (lo, hi)}, n_sigma) -- a janela de veto REAL de cada variavel que entra no veto."""
    if fit_results_path is None:
        applied = _applied_veto_windows(channel)
        if applied is not None:
            return applied
    channel_upper = channel.upper()
    veto_config_path = veto_config_path or f"configs/veto/veto_{channel_upper}.yaml"
    veto_cfg = {}
    if os.path.exists(veto_config_path):
        with open(veto_config_path) as f:
            veto_cfg = yaml.safe_load(f) or {}
    n_sigma = veto_cfg.get("step5_charm_veto_study", {}).get("n_sigma", 3.0)

    fit_results_path = fit_results_path or os.path.join(
        results_dir(channel, ".", "VETO"), f"fit_results_{channel_upper}.yaml")
    if not os.path.exists(fit_results_path):
        print(f"[AVISO] {fit_results_path} nao encontrado -- o PDF de todas as hipoteses sai sem "
              f"a faixa vermelha (rode o step5 pra ter mu/sigma_eff reais).")
        return {}, n_sigma
    with open(fit_results_path) as f:
        fit_results = yaml.safe_load(f) or {}

    partner_of = {}
    for c in combos:
        partner_of[c["v1"]] = c["v2"]
        partner_of[c["v2"]] = c["v1"]

    windows = {}
    for var, partner in partner_of.items():
        fit = fit_results.get(f"{var}_SYM") or fit_results.get(f"{partner}_SYM")
        if fit is None:
            continue
        k = 1000.0 if fit["mu"] > 100 else 1.0
        mu, sigma_eff = fit["mu"] / k, fit["sigma_eff"] / k
        windows[var] = (mu - n_sigma * sigma_eff, mu + n_sigma * sigma_eff)
    for study in veto_cfg.get("step5_charm_veto_study", {}).get("veto_studies", []):
        for var, src in (study.get("window_from_fit") or {}).items():
            if var in windows:
                continue
            fit = fit_results.get(f"{src}_SYM") or fit_results.get(src)
            if fit is not None:
                k = 1000.0 if fit["mu"] > 100 else 1.0
                windows[var] = ((fit["mu"] - n_sigma * fit["sigma_eff"]) / k, (fit["mu"] + n_sigma * fit["sigma_eff"]) / k)
    return windows, n_sigma


def _plot_twobody_grid(channel, path_pattern, variables, xrange, ref_mass_gev, ref_label,
                        out_path, hist_label, nbins=NBINS, normalize=False,
                        color=COLORS["post_pid"], veto_windows=None):
    """Renderizador comum dos PDFs 3 e 4: 1 painel por variavel de `variables`, mesma grade dinamica dos outros PDFs
    (_make_grid_axes), linha tracejada na massa de referencia (`ref_mass_gev`) e faixa vermelha so nas variaveis
    que estiverem em `veto_windows`."""
    if not variables:
        return None
    data = _load_mass_arrays(path_pattern, variables, channel=channel)
    if not data:
        print(f"[AVISO] Nada lido de {path_pattern} -- pulando {os.path.basename(out_path)}.")
        return None

    _apply_hep_style()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    veto_windows = veto_windows or {}

    fig, axes = _make_grid_axes(len(variables), n_cols=_twobody_ncols(variables, channel))
    panels = []
    for ax, var in zip(axes, variables):
        values = data.get(var)
        curves = []
        if values is not None and len(values):
            h, edges, _ = ax.hist(values, bins=nbins, range=xrange, histtype="step", lw=LINEWIDTH,
                                   color=color, density=normalize, label=hist_label)
            curves.append(_step_points(edges, h))
        window = veto_windows.get(var)
        if window is not None:
            ax.axvspan(*window, color=COLORS["veto_band"], alpha=0.12, zorder=1, label="Veto")
        _style_panel(ax, var, channel, xrange, normalize,
                      ref_mass_gev=ref_mass_gev, ref_label=ref_label)
        panels.append((ax, [_add_legend(ax, curves, xrange)], curves))

    grid_header(fig, channel, fontsize=FONT["legend"])
    fig.tight_layout()
    raise_ceiling_under(fig, panels)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[SUCCESS] PDF salvo em: {out_path}")
    return out_path


def plot_d0_mass_all_hypotheses(channel, path_pattern, veto_config_path=None, output_dir=None,
                                 normalize=False, nbins=NBINS, xrange=None):
    """PDF 3 -- massa de dois corpos na janela do D0, TODAS as possibilidades de crossfeed disponiveis (nao so as de
    "variable_pairs")."""
    channel_upper = channel.upper()
    variables, windows, n_sigma = _panels_and_veto_windows(channel, path_pattern, veto_config_path)
    if not variables:
        return None
    if xrange is None:
        xrange = _resolve_d0cfg_range(channel, veto_config_path, "all_hyp_plot_range_gev",
                                       _resolve_plot_range(channel, veto_config_path))
    out_dir = output_dir or results_dir(channel, ".", "VETO")
    out_path = os.path.join(out_dir, f"D0_mass_all_hypotheses_{channel_upper}.pdf")
    n_veto = sum(1 for v in variables if v in windows)
    print(f"[INFO] {channel_upper}: {len(variables)} combinacoes de dois corpos, {n_veto} com veto "
          f"(+-{n_sigma:g} sigma_eff).")
    return _plot_twobody_grid(
        channel, path_pattern, variables, xrange, D0_MASS_GEV, r"$m_{D^0}$",
        out_path, hist_label="PID",
        nbins=nbins, normalize=normalize, veto_windows=windows,
    )


def plot_b0_twobody_mass(channel, path_pattern, veto_config_path=None, output_dir=None,
                          normalize=False, nbins=NBINS, xrange=None, ref_mass_gev=B0_MASS_GEV):
    """PDF 4 -- as MESMAS variaveis de dois corpos do PDF 3, so que na janela de massa do B0."""
    channel_upper = channel.upper()
    variables = get_all_twobody_variables(channel, path_pattern)
    if not variables:
        return None
    if xrange is None:
        xrange = _resolve_d0cfg_range(channel, veto_config_path, "b0_plot_range_gev", B0_ZOOM_RANGE)
    out_dir = output_dir or results_dir(channel, ".", "VETO")
    out_path = os.path.join(out_dir, f"B0_twobody_mass_{channel_upper}.pdf")
    return _plot_twobody_grid(
        channel, path_pattern, variables, xrange, ref_mass_gev, r"$m_{B^0}$",
        out_path, hist_label="PID",
        nbins=nbins, normalize=normalize,
    )


B0_STAGES = (
    {"label": "Vertex + kin.",       "folder": "V_K",       "prefix": "l1"},
    {"label": "Loose PID",           "folder": "PID_LOOSE", "prefix": "l2"},
    {"label": "Tight PID",           "folder": "PID_TIGHT", "prefix": "l3"},
    {"label": "After veto",          "folder": "VETO",      "prefix": "l4"},
)


def _stage_paths(channel, results_root=".", stages=B0_STAGES):
    """[(label, path)] das etapas que EXISTEM no disco, na ordem de B0_STAGES."""
    channel_upper = channel.upper()
    found = []
    for stage in stages:
        path = datasets.locate_dataset(os.path.join(
            results_root, f"RESULTS_{channel_upper}", stage["folder"], f"{stage['prefix']}_data_{channel_upper}.root"))
        if glob.glob(path):
            found.append((stage["label"], path))
        else:
            print(f"[AVISO] Etapa '{stage['label']}' sem arquivo ({path}) -- fica de fora do PDF "
                  f"de B0 por etapa do canal {channel_upper}.")
    return found


def plot_b0_twobody_mass_by_stage(channel, results_root=".", veto_config_path=None,
                                   output_dir=None, nbins=NBINS, xrange=None,
                                   ref_mass_gev=B0_MASS_GEV, stages=B0_STAGES):
    """Gera os PDFs 5 e 6 de uma vez (ver o cabecalho da secao acima)."""
    channel_upper = channel.upper()
    outputs = {"raw": None, "normalized": None}

    paths = _stage_paths(channel, results_root, stages)
    if not paths:
        print(f"[AVISO] Nenhuma etapa de selecao encontrada pro canal {channel_upper} -- "
              f"sem PDF de B0 por etapa.")
        return outputs

    variables = get_all_twobody_variables(channel, paths[-1][1])
    if not variables:
        return outputs

    if xrange is None:
        xrange = _resolve_d0cfg_range(channel, veto_config_path, "b0_plot_range_gev", B0_ZOOM_RANGE)
    edges = np.linspace(xrange[0], xrange[1], nbins + 1)
    bin_width = edges[1] - edges[0]

    stage_counts = []
    for label, path in paths:
        arrays = _load_mass_arrays(path, variables, channel=channel)
        if not arrays:
            print(f"[AVISO] Nada lido de {path} -- etapa '{label}' fica de fora.")
            continue
        stage_counts.append((label, {var: np.histogram(values, bins=edges)[0]
                                      for var, values in arrays.items()}))
        del arrays
    if not stage_counts:
        return outputs

    _apply_hep_style()
    out_dir = output_dir or results_dir(channel, results_root, "VETO")
    os.makedirs(out_dir, exist_ok=True)

    for normalize in (False, True):
        fig, axes = _make_grid_axes(len(variables), n_cols=_twobody_ncols(variables, channel))
        panels = []
        for ax, var in zip(axes, variables):
            curves = []
            for i, (label, counts) in enumerate(stage_counts):
                y = counts.get(var)
                if y is None or not y.sum():
                    continue
                if normalize:
                    y = y / (y.sum() * bin_width)
                ax.stairs(y, edges, lw=LINEWIDTH, label=label,
                          color=LEVEL_COLORS[i % len(LEVEL_COLORS)],
                          linestyle=LEVEL_LINESTYLES[i % len(LEVEL_LINESTYLES)])
                curves.append(_step_points(edges, y))
            _style_panel(ax, var, channel, xrange, normalize,
                          ref_mass_gev=ref_mass_gev, ref_label=r"$m_{B^0}$")
            panels.append((ax, [_add_legend(ax, curves, xrange)], curves))

        grid_header(fig, channel_upper, fontsize=FONT["legend"])
        fig.tight_layout()
        raise_ceiling_under(fig, panels)
        suffix = "_normalized" if normalize else ""
        out_path = os.path.join(out_dir, f"B0_twobody_mass_by_stage_{channel_upper}{suffix}.pdf")
        fig.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
        print(f"[SUCCESS] PDF salvo em: {out_path}")
        outputs["normalized" if normalize else "raw"] = out_path

    return outputs


def _has_misid(branch, channel):
    """True se alguma das 2 tracks de `branch` esta sob hipotese de massa diferente da especie verdadeira do canal
    (CHANNEL_COMPOSITION)."""
    m_index, species = _mass_var_species(branch, channel)
    true_species = CHANNEL_COMPOSITION.get(channel.upper())
    if species is None or true_species is None:
        return False
    return any(species[p - 1] != true_species[p - 1] for p in _M_INDEX_POSITIONS[m_index])


def _resolve_b_mass_range(channel, veto_config_path=None):
    """d0_veto_plots.b_mass_plot_range_gev do veto_<CH>.yaml > mass_range_gev de
    configs/final_mass/final_mass_<CH>.yaml (o MESMO range do MASS_LEVELS_<CH>.pdf) > B_MASS_ZOOM_RANGE."""
    default = B_MASS_ZOOM_RANGE
    final_mass_path = f"configs/final_mass/final_mass_{channel.upper()}.yaml"
    if os.path.exists(final_mass_path):
        with open(final_mass_path) as f:
            rng = ((yaml.safe_load(f) or {}).get("final_mass") or {}).get("mass_range_gev")
        if rng:
            default = (float(rng[0]), float(rng[1]))
    return _resolve_d0cfg_range(channel, veto_config_path, "b_mass_plot_range_gev", default)


def _count_entries(path_pattern):
    files = glob.glob(path_pattern) if path_pattern else []
    if not files:
        return None
    return int(ROOT.RDataFrame(get_tree_name(files[0]), files).Count().GetValue())


def plot_b_mass_d0_vetoed(channel, l3_path_pattern, veto_config_path=None, fit_results_path=None,
                           l4_path_pattern=None, output_dir=None, nbins=NBINS, xrange=None,
                           mass_branch=None):
    """PDF 7 -- ver o cabecalho da secao. So leitura."""
    from .veto_config import applied_windows
    from .veto_uniform import vclass

    channel_upper = channel.upper()
    eff_path = os.path.join(results_dir(channel, ".", "VETO"), f"veto_effective_{channel_upper}.yaml")
    with open(eff_path) as f:
        windows = applied_windows(yaml.safe_load(f) or {})
    mass_branch = mass_branch or resolve_mass_branch_data(channel)
    if xrange is None:
        xrange = _resolve_b_mass_range(channel, veto_config_path)

    files = sorted(glob.glob(l3_path_pattern))
    if not files:
        raise FileNotFoundError(f"{channel_upper}: L3 do dado nao encontrado ({l3_path_pattern})")
    raw = ROOT.RDataFrame(get_tree_name(files[0]), files).AsNumpy([mass_branch] + list(windows))
    data = {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}
    mass = data[mass_branch] / 1000.0

    misid_vars = [v for v in windows if vclass(v, channel_upper) == "mis"]
    true_vars = [v for v in windows if v not in misid_vars]
    in_true = np.zeros(len(mass), dtype=bool)
    in_misid = np.zeros(len(mass), dtype=bool)
    for var, (lo, hi) in windows.items():
        values = data[var]
        vetoed = ~((values < lo) | (values > hi))
        if var in misid_vars:
            in_misid |= vetoed
        else:
            in_true |= vetoed
    only_misid = in_misid & ~in_true
    n_removed = int((in_true | in_misid).sum())
    print(f"[INFO] {channel_upper}: veto de D0 remove {n_removed}/{len(mass)} candidatos -- true D0: "
          f"{int(in_true.sum())} ({', '.join(true_vars) or '-'}); so mis-ID: {int(only_misid.sum())} "
          f"({', '.join(misid_vars) or '-'}); nos 2 tipos: {int((in_true & in_misid).sum())}.")
    n_l4 = _count_entries(l4_path_pattern)
    if n_l4 is not None and n_l4 != len(mass) - n_removed:
        print(f"[AVISO] {channel_upper}: L3 - removidos = {len(mass) - n_removed}, mas o L4 tem {n_l4} "
              f"-- a mascara deste plot nao bate com o veto aplicado (L4 desatualizado?).")

    _apply_hep_style()
    out_dir = output_dir or results_dir(channel, ".", "VETO")
    os.makedirs(out_dir, exist_ok=True)
    edges = np.linspace(xrange[0], xrange[1], nbins + 1)
    h_all = np.histogram(mass, bins=edges)[0]
    h_true = np.histogram(mass[in_true], bins=edges)[0]
    h_misid = np.histogram(mass[only_misid], bins=edges)[0]

    n_all = int(h_all.sum())
    bin_width = edges[1] - edges[0]

    def _count(n):
        n = int(n)
        return f"{n} ({100.0 * n / n_all:.1f}%)" if n_all else f"{n}"

    fig, (ax_log, ax_lin) = plt.subplots(1, 2, figsize=(40, 17))
    bin_mev = bin_width * 1e3
    peak = max(int(h_all.max()), 1)
    for ax, log in ((ax_log, True), (ax_lin, False)):
        ax.stairs(h_all, edges, color=COLORS["before_bmass"], lw=LINEWIDTH, zorder=5,
                  label=f"Before veto: {n_all}")
        if true_vars:
            if not log:
                ax.stairs(h_true, edges, fill=True, color=COLORS["vetoed_true"], alpha=0.55, lw=0, zorder=2)
            ax.stairs(h_true, edges, baseline=None, color=COLORS["vetoed_true"], lw=LINEWIDTH, zorder=4,
                      label=rf"True $D^0$: {_count(h_true.sum())}")
        if misid_vars:
            if not log:
                patch = ax.stairs(h_misid, edges, fill=True, facecolor=to_rgba(COLORS["vetoed_misid"], 0.30),
                                  edgecolor=COLORS["vetoed_misid_bars"], hatch="///", lw=0, zorder=3)
                if hasattr(patch, "set_hatch_linewidth"):
                    patch.set_hatch_linewidth(2.5)
            ax.stairs(h_misid, edges, baseline=None, color=COLORS["vetoed_misid_bars"], lw=LINEWIDTH,
                      linestyle="--", zorder=4, label=rf"Mis-ID $D^0$: {_count(h_misid.sum())}")
        ax.set_xlim(xrange)
        if log:
            ax.set_yscale("log")
            low = max(min([h[h > 0].min() for h in (h_all, h_true, h_misid) if (h > 0).any()] or [1]), 1)
            ax.set_ylim(low * 0.5, peak * 3)
        else:
            ax.set_ylim(0, peak * 1.08)
        ax.set_xlabel(_mass_xlabel(channel_upper, "GeV"), fontsize=FONT["label"])
        ax.set_ylabel(rf"Candidates / ({bin_mev:.3g} MeV/$c^2$)", fontsize=FONT["label"])
        ax.tick_params(axis="both", which="major", labelsize=FONT["tick"])

    handles, labels = ax_lin.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=FONT["label"], frameon=False,
               handlelength=3.0, columnspacing=2.5, bbox_to_anchor=(0.5, 0.0))
    grid_header(fig, channel_upper, fontsize=FONT["legend"])
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    out_path = os.path.join(out_dir, f"B_mass_D0_vetoed_{channel_upper}.pdf")
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[SUCCESS] PDF salvo em: {out_path}")
    return out_path


def run_d0_veto_plots(channel, results_root=".", normalize=NORMALIZE, nbins=NBINS,
                       show_veto_window=SHOW_VETO_WINDOW):
    channel_upper = channel.upper()
    pre_pid_path = datasets.dataset_path(channel, "L1", "data", results_root)
    pre_kwargs = {}
    if not os.path.exists(pre_pid_path):
        pre_pid_path = datasets.dataset_path(channel, "L2", "data", results_root)
        pre_kwargs = {"pre_label": "PID (loose)", "post_label": "PID (tight)"}
    post_pid_path = datasets.dataset_path(channel, "L3", "data", results_root)

    out_pre_post = plot_d0_distributions_pre_post_pidcut(
        channel, pre_pid_path, post_pid_path, nbins=nbins, **pre_kwargs,
    )
    out_before_after = plot_d0_distributions_before_after_veto(
        channel, post_pid_path, normalize=normalize, nbins=nbins, show_veto_window=show_veto_window,
    )
    veto_out_dir = results_dir(channel, results_root, "VETO")
    out_all_hyp = plot_d0_mass_all_hypotheses(
        channel, post_pid_path, output_dir=veto_out_dir, normalize=normalize, nbins=nbins,
    )
    out_b0 = plot_b0_twobody_mass(
        channel, post_pid_path, output_dir=veto_out_dir, normalize=normalize, nbins=nbins,
    )
    out_by_stage = plot_b0_twobody_mass_by_stage(
        channel, results_root=results_root, output_dir=veto_out_dir, nbins=nbins,
    )
    out_b_vetoed = plot_b_mass_d0_vetoed(
        channel, post_pid_path, output_dir=veto_out_dir, nbins=nbins,
        l4_path_pattern=datasets.dataset_path(channel, "L4", "data", results_root),
    )
    return {"pre_post_pidcut": out_pre_post, "before_after": out_before_after,
            "d0_all_hypotheses": out_all_hyp, "b0_twobody": out_b0,
            "b0_by_stage": out_by_stage.get("raw"),
            "b0_by_stage_normalized": out_by_stage.get("normalized"),
            "b_mass_d0_vetoed": out_b_vetoed}
