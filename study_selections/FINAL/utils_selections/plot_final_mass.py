"""Etapa "final_mass" (opcional, PRESENTATION-ONLY -- nunca filtra/reprocessa nenhum dado do pipeline, so le
arquivos ja gerados pelas etapas anteriores)."""

import itertools
import logging
import os
import re

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
import numpy as np
import ROOT
import yaml

try:
    import mplhep as hep
    _HAS_MPLHEP = True
except ImportError:
    _HAS_MPLHEP = False

from . import datasets
from .common import get_tree_name, get_channel_decay_latex, CHANNEL_COMPOSITION
from .cut_expressions import cut_to_cpp, split_top_level, tidy_expression
from .cutflow import stage_table

_MASS_TMP = "_final_mass_tmp"
_HIST_IDS = itertools.count()

_STYLE_APPLIED = False

_SPECIES_LATEX = {"K": "K", "PI": r"\pi", "P": "p"}

# cor de cada etapa, pela ordem dos levels do configs/final_mass (HLT1, HLT2, loose, V+K, PID loose, PID tight, veto,
# MVA); sem roxo/lilas
LEVEL_COLORS = ["#000000", "#1f4fd8", "#d62728", "#7d3c98", "#e6ac00", "#1baf7a", "#ff8c00", "#00a3c4"]
LEVEL_LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-.", ":"]

MASS_FS = {"label": 48, "tick": 45, "legend": 32, "decay": 42, "wip": 32, "lumi": 28, "nodata": 45}
MASS_RC = {"axes.labelsize": MASS_FS["label"], "xtick.labelsize": MASS_FS["tick"],
           "ytick.labelsize": MASS_FS["tick"], "legend.fontsize": MASS_FS["legend"],
           "axes.linewidth": 2.7, "xtick.major.width": 2.7, "ytick.major.width": 2.7,
           "xtick.major.size": 16, "ytick.major.size": 16, "xtick.minor.size": 10, "ytick.minor.size": 10}
MASS_LINEWIDTH = 3.5


def _big_fonts(fn):
    """Roda o plot de massa com MASS_RC (fontes grandes), sem mexer no estilo global."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _apply_presentation_style()
        with plt.rc_context(MASS_RC):
            return fn(*args, **kwargs)
    return wrapper


def _apply_presentation_style():
    """Estilo dos plots de massa: LHCb2."""
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return
    _STYLE_APPLIED = True
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    if _HAS_MPLHEP:
        try:
            hep.style.use("LHCb2")
        except Exception:
            pass
    else:
        print("[AVISO] mplhep nao instalado -- plots de final_mass usarao o estilo matplotlib padrao.")
    plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif", "serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rc("axes", labelsize=28)
    plt.rc("xtick", labelsize=24)
    plt.rc("ytick", labelsize=24)
    plt.rc("legend", fontsize=22)


def _mass_xlabel(channel, unit="MeV"):
    """"$m(K,K,K)$ [MeV/$c^2$]" a partir de CHANNEL_COMPOSITION -- NUNCA hardcoded por canal (mesma filosofia do
    resto do pipeline)."""
    comp = CHANNEL_COMPOSITION.get(channel.upper())
    if not comp:
        return rf"$m$ [{unit}/$c^2$]"
    parts = ",".join(_SPECIES_LATEX.get(s, s) for s in comp)
    return rf"$m({parts})$ [{unit}/$c^2$]"


def _mass_header(ax, lumi_pb, energy_tev):
    """Cabecalho dos plots de massa, numa linha logo ACIMA do quadro: "LHCb unofficial" a esquerda (em cima do
    eixo y) e sqrt(s) + luminosidade a direita. Se os dois nao couberem, o _tidy_texts diminui a fonte."""
    kw = dict(transform=ax.transAxes, va="baseline")
    left = ax.text(0.0, 1.025, r"$\mathbf{LHCb}$ unofficial", ha="left", fontsize=MASS_FS["wip"], **kw)
    right = ax.text(1.0, 1.025, rf"$\sqrt{{s}} = {energy_tev:g}$ TeV, $\mathcal{{L}} = {lumi_pb / 1000.0:g}$ fb$^{{-1}}$",
                    ha="right", fontsize=MASS_FS["lumi"], **kw)
    ax._mass_header_texts = (left, right)


def _decay_text(ax, channel, x=0.04):
    """Nome do decaimento no canto de cima a esquerda (guardado no ax: a legenda desce se bater nele)."""
    ax._mass_decay_text = ax.text(x, 0.95, get_channel_decay_latex(channel), transform=ax.transAxes,
                                  fontsize=MASS_FS["decay"], va="top")


def _tidy_texts(ax, renderer):
    """Depois de um draw: (1) cabecalho -- LHCb unofficial e sqrt(s)/lumi diminuem juntos ate ficar um vao entre eles;
    (2) legenda que bate no nome do decaimento desce pra baixo dele; (3) titulo do eixo y mais alto que o quadro
    diminui. Devolve True se mexeu em alguma coisa."""
    frame = ax.get_window_extent(renderer)
    changed = False
    head = getattr(ax, "_mass_header_texts", None)
    if head:
        for _ in range(40):
            a, b = (t.get_window_extent(renderer) for t in head)
            if a.x1 + 0.04 * frame.width <= b.x0 or head[0].get_fontsize() <= 12:
                break
            for t in head:
                t.set_fontsize(t.get_fontsize() * 0.95)
            changed = True
    leg, dec = ax.get_legend(), getattr(ax, "_mass_decay_text", None)
    if leg is not None and dec is not None:
        db = dec.get_window_extent(renderer)
        if leg.get_window_extent(renderer).overlaps(db):
            y = ax.transAxes.inverted().transform((db.x0, db.y0))[1]
            leg.set_bbox_to_anchor((1.0, y - 0.02), transform=ax.transAxes)
            changed = True
    yl = ax.yaxis.label
    for _ in range(40):
        if yl.get_window_extent(renderer).height <= frame.height or yl.get_fontsize() <= 12:
            break
        yl.set_fontsize(yl.get_fontsize() * 0.95)
        changed = True
    return changed


def _finish_axes(fig, axes_logs):
    """Folga do eixo y de cada painel (_ylim_clear_of_text) e uma ultima passada do _tidy_texts com o layout final
    (o tight_layout de um painel mexe no tamanho dos outros)."""
    ks = [_ylim_clear_of_text(ax, log) for ax, log in axes_logs]
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, _ in axes_logs:
        _tidy_texts(ax, renderer)
    return ks


_LEVEL_SOURCES = ("point", "stage", "data_path")


def check_level(channel, level):
    """Nivel do configs/final_mass no formato atual (um de point / stage / data_path+mc_path)."""
    if "folder_prefix" in level or "file_prefix" in level:
        raise ValueError(f"configs/final_mass ({channel}): nivel {level.get('name')!r} no formato antigo "
                         f"(folder_prefix/file_prefix) -- use point: L2|pid_tight|L3|L4, stage: <etapa> ou "
                         f"data_path/mc_path (ver configs/final_mass/final_mass_KKK.yaml)")
    if sum(bool(level.get(k)) for k in _LEVEL_SOURCES) != 1:
        raise ValueError(f"configs/final_mass ({channel}): nivel {level.get('name')!r} precisa de UM entre "
                         f"point, stage e data_path/mc_path")


def stage_level_key(stage, paths_config=None):
    """Chave do nivel nao gravado no stage_mass/stage_dalitz (selection_chain."""
    st = datasets.selection_stage(stage, paths_config)
    return st["folder"] if st["folder"] != "base_sel" else st["name"]


def _level_files(channel, level, kind, paths_config=None):
    """Arquivos do nivel (todas as amostras), so os que existem."""
    from .dalitz import _sample_files
    if level.get("point"):
        return _sample_files(datasets.point_files(channel, level["point"], kind, paths_config=paths_config))
    if level.get("stage"):
        saved = {st for st, _, _ in datasets.stage_datasets(channel, paths_config)}
        if level["stage"] not in saved:
            return []
        return _sample_files(datasets.stage_files(channel, level["stage"], kind, paths_config=paths_config))
    path = level.get(f"{kind}_path")
    return _sample_files(datasets.expand_data_root(path, paths_config)) if path else []


def _mass_level_from_files(files, branch, xlim, bins, signal_region):
    """Histograma de massa (MeV) + contagens de um nivel (todas as amostras juntas), por contagem lazy."""
    tree_name = get_tree_name(files[0])
    v_files = ROOT.std.vector("string")()
    for f in files:
        v_files.push_back(f)
    rdf = ROOT.RDataFrame(tree_name, v_files)
    if branch not in {str(c) for c in rdf.GetColumnNames()}:
        print(f"[AVISO] Branch '{branch}' nao encontrada em {files[0]} -- nivel vazio nesse plot.")
        return None
    xmin, xmax = float(xlim[0]), float(xlim[1])
    smin, smax = float(signal_region[0]), float(signal_region[1])
    g = rdf.Define(_MASS_TMP, f"double({branch})")
    hist = g.Histo1D((f"h_level_mass_{next(_HIST_IDS)}", "", int(bins), xmin, xmax), _MASS_TMP)
    n_total = g.Filter(f"{_MASS_TMP} >= {xmin} && {_MASS_TMP} <= {xmax}").Count()
    n_signal = g.Filter(f"{_MASS_TMP} >= {smin} && {_MASS_TMP} <= {smax}").Count()
    th = hist.GetValue()
    return {"counts": [int(round(th.GetBinContent(i))) for i in range(1, th.GetNbinsX() + 1)],
            "n_total": int(n_total.GetValue()), "n_signal": int(n_signal.GetValue())}


def _stage_mass_levels(channel, results_root, xlim, bins, signal_region, paths_config=None):
    """Niveis NAO gravados vindos da selecao acumulada (RESULTS_<CH>/base_sel/stage_mass_<CH>.yaml, MeV) -- so vale
    se o range/bins/regiao de sinal de la sao os do configs/final_mass de agora (senao nao da pra re-
    histogramar)."""
    path = datasets.stage_mass_path(channel, results_root, paths_config)
    if not os.path.exists(path):
        print(f"[AVISO] final_mass ({channel}): sem {path} -- as etapas nao gravadas ficam sem massa "
              f"(ele sai da etapa 'selection' quando o configs/final_mass ja esta em MeV).")
        return {}
    with open(path, "r") as f:
        st = yaml.safe_load(f) or {}
    same = ([float(x) for x in st.get("xlim", [])] == [float(x) for x in xlim]
            and int(st.get("bins", -1)) == int(bins)
            and [float(x) for x in st.get("signal_region_mev", [])] == [float(x) for x in signal_region])
    if not same:
        print(f"[AVISO] {path} foi gerado com outro range/bins/regiao de sinal que o configs/final_mass "
              f"atual -- rode a etapa 'selection' de novo pra ter os niveis nao gravados.")
        return {}
    return st.get("levels") or {}


def load_level_masses(channel, levels, mass_branch, xlim, bins, signal_region, results_root=".",
                      paths_config=None):
    """levels: lista de dicts {"name", "label", e UM entre "point" / "stage" / "data_path"+"mc_path"} (ver
    check_level)."""
    channel_upper = channel.upper()
    stage_levels = None
    out = {}
    for level in levels:
        check_level(channel_upper, level)
        name = level["name"]
        lvl = None
        files = _level_files(channel_upper, level, "data", paths_config)
        if files:
            lvl = _mass_level_from_files(files, mass_branch, xlim, bins, signal_region)
        elif level.get("stage"):
            if stage_levels is None:
                stage_levels = _stage_mass_levels(channel_upper, results_root, xlim, bins, signal_region,
                                                  paths_config)
            lvl = stage_levels.get(stage_level_key(level["stage"], paths_config))
            if lvl is not None:
                print(f"[INFO] final_mass ({channel_upper}/{name}): etapa nao gravada -- massa vinda "
                      f"das contagens da selecao acumulada.")
        if lvl is None:
            print(f"[AVISO] final_mass ({channel_upper}/{name}): sem dado -- nivel pulado "
                  f"(rode a etapa correspondente primeiro).")
        out[name] = {"data": lvl}
    return out


def _draw_level(ax, lvl, xlim, bins, i, label):
    """Desenha um nivel a partir das contagens (density=True); o 1o nivel preenchido."""
    edges = np.linspace(float(xlim[0]), float(xlim[1]), int(bins) + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    color = LEVEL_COLORS[i % len(LEVEL_COLORS)]
    ls = LEVEL_LINESTYLES[i % len(LEVEL_LINESTYLES)]
    if i == 0:
        ax.hist(centers, bins=edges, weights=lvl["counts"], density=True, histtype="stepfilled",
                alpha=0.2, color=color, edgecolor=color, linewidth=3, linestyle=ls, label=label)
    else:
        ax.hist(centers, bins=edges, weights=lvl["counts"], density=True, histtype="step",
                linewidth=3, color=color, linestyle=ls, label=label)


@_big_fonts
def plot_channel_mass_lin_log(channel, mass_branch, xlim, bins, levels, level_masses,
                               output_dir, lumi_pb, energy_tev):
    _apply_presentation_style()
    channel_upper = channel.upper()
    xmin, xmax = float(xlim[0]), float(xlim[1])
    os.makedirs(output_dir, exist_ok=True)

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(26, 12), sharey=False)

    print(f"\n{'='*40}\nCANAL: {channel_upper} | Intervalo: [{xmin:.0f}, {xmax:.0f}] MeV/c^2\n{'='*40}")

    n0 = None
    for i, level in enumerate(levels):
        name, label = level["name"], level["label"]
        lvl = level_masses.get(name, {}).get("data")
        if lvl is None:
            print(f"[{label:20s}] SEM DADO (nivel nao encontrado/gerado ainda)")
            continue
        n = lvl["n_total"]
        if i == 0:
            n0 = n
        pct = (n / n0 * 100) if n0 else 0
        print(f"[{label:20s}] Eventos: {n:<8} | Retencao: {pct:6.2f}%")

        for ax in (ax_lin, ax_log):
            _draw_level(ax, lvl, xlim, bins, i, label)

    xlabel = _mass_xlabel(channel_upper)
    for ax, is_log in ((ax_lin, False), (ax_log, True)):
        ax.set_xlabel(xlabel)
        ax.set_xlim(xmin, xmax)
        ax.set_ylabel("Density")
        ax.grid(False)
        if is_log:
            ax.set_yscale("log")
        _decay_text(ax, channel_upper, x=0.05)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
        _mass_header(ax, lumi_pb, energy_tev)

    plt.tight_layout()
    ks = _finish_axes(fig, ((ax_lin, False), (ax_log, True)))
    for k, tag in zip(ks, ("linear", "log")):
        if k:
            print(f"[INFO] {channel_upper}: painel {tag} com {round((k - 1) * 100)}% de folga acima do maximo")
    out_path = os.path.join(output_dir, f"MASS_LEVELS_{channel_upper}.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] PDF (lin+log, {channel_upper}) salvo em: {out_path}")
    return out_path


FINAL_MASS_SUBDIRS = {"mass": "mass", "dalitz": "dalitz", "cutflow": "cutflow", "efficiency": "efficiency"}


def final_mass_dir(plots_root, kind):
    """Pasta (criada) de um tipo de saida do final_mass: final_mass_dir(root, "mass") -> root/mass."""
    path = os.path.join(plots_root, FINAL_MASS_SUBDIRS[kind])
    os.makedirs(path, exist_ok=True)
    return path


MASS_LINESTYLES = ["-", "--", ":"]
DEFAULT_EXTRA_OVERLAYS = [["pid_tight", "pid_veto", "mva"]]


def _mass_sequence(names, extra_overlays=None):
    """Lista de grupos de etapas (cada grupo = 1 PDF) na ordem: cada etapa, cada par de vizinhas, extras."""
    seq, prev = [], None
    for name in names:
        seq.append([name])
        if prev is not None:
            seq.append([prev, name])
        prev = name
    for group in (DEFAULT_EXTRA_OVERLAYS if extra_overlays is None else extra_overlays):
        present = [g for g in group if g in names]
        if len(present) >= 2:
            seq.append(present)
    return seq


def _level_curves(levels, level_masses):
    """{nome: (MassLevel, label, cor)} das etapas com dado; a cor segue o indice da etapa nos levels."""
    out = {}
    for i, lv in enumerate(levels):
        d = level_masses.get(lv["name"], {}).get("data")
        if d is not None:
            out[lv["name"]] = (d, lv["label"], LEVEL_COLORS[i % len(LEVEL_COLORS)])
    return out


def _draw_mass_axes(ax, channel, xlim, bins, curves, log, lumi_pb, energy_tev):
    """Um painel: curvas [(MassLevel, label, cor)] em contagem bruta, so linhas, fontes MASS_FS."""
    xmin, xmax = float(xlim[0]), float(xlim[1])
    edges = np.linspace(xmin, xmax, int(bins) + 1)
    bin_mev = (xmax - xmin) / int(bins)
    for k, (lvl, label, color) in enumerate(curves):
        ax.stairs(np.asarray(lvl["counts"], dtype=float), edges, color=color,
                  linestyle=MASS_LINESTYLES[k % len(MASS_LINESTYLES)], linewidth=MASS_LINEWIDTH, label=label)
    ax.set_xlabel(_mass_xlabel(channel))
    ax.set_xlim(xmin, xmax)
    ylabel = rf"Candidates / ({bin_mev:g} MeV/$c^2$)"
    ymax = max((max(lvl["counts"]) for lvl, _, _ in curves if len(lvl["counts"])), default=0)
    if not log and ymax >= 1e4:
        # o fator 10^p vai no titulo do eixo (o "1e6" do matplotlib fica em cima do eixo y e bate no cabecalho)
        p = 3 * int(np.log10(ymax) // 3)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _, p=p: f"{y / 10 ** p:g}"))
        ylabel = rf"$10^{{{p}}}$ " + ylabel
    ax.set_ylabel(ylabel)
    ax.grid(False)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.5)
    else:
        ax.set_ylim(bottom=0)
    _decay_text(ax, channel)
    if curves:
        leg = ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right",
                        handlelength=2.6)
        for line in leg.get_lines():
            line.set_linewidth(MASS_LINEWIDTH)
    else:
        ax.text(0.5, 0.5, "(no data)", transform=ax.transAxes, ha="center", va="center",
                fontsize=MASS_FS["nodata"], color="black")
    _mass_header(ax, lumi_pb, energy_tev)


def _clean_numbered(output_dir, tag):
    """Apaga os NN_<tag>_*.pdf antigos (lista de etapas antiga nao deixa plot sobrando)."""
    pat = re.compile(rf"^\d{{2}}_{re.escape(tag)}_.*\.pdf$")
    for old in os.listdir(output_dir):
        if pat.match(old):
            os.remove(os.path.join(output_dir, old))


@_big_fonts
def plot_channel_mass_sequence(channel, xlim, bins, levels, level_masses, output_dir, lumi_pb, energy_tev,
                               extra_overlays=None):
    """Sequencia de um canal (linear | log lado a lado) em output_dir (final_mass/mass/)."""
    ch = channel.upper()
    os.makedirs(output_dir, exist_ok=True)
    _clean_numbered(output_dir, ch)
    curves = _level_curves(levels, level_masses)
    if not curves:
        print(f"[AVISO] {ch}: nenhuma etapa com dado -- plots de massa por etapa nao gerados.")
        return []
    names = [lv["name"] for lv in levels if lv["name"] in curves]
    outputs = []
    for n, group in enumerate(_mass_sequence(names, extra_overlays), start=1):
        path = os.path.join(output_dir, f"{n:02d}_{ch}_{'_vs_'.join(group)}.pdf")
        fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(26, 12))
        for ax, log in ((ax_lin, False), (ax_log, True)):
            _draw_mass_axes(ax, ch, xlim, bins, [curves[g] for g in group], log, lumi_pb, energy_tev)
        plt.tight_layout()
        _finish_axes(fig, ((ax_lin, False), (ax_log, True)))
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        outputs.append(path)
    print(f"[SUCCESS] {len(outputs)} PDFs de massa por etapa ({ch}, contagem bruta, lin | log) em: {output_dir}")
    return outputs


@_big_fonts
def plot_all_channels_mass_sequence(channel_entries, output_dir, lumi_pb, energy_tev):
    """A MESMA sequencia, com os canais numa grade (2x2 pra 4 canais), SO linear, contagem bruta."""
    os.makedirs(output_dir, exist_ok=True)
    _clean_numbered(output_dir, "ALL")
    if not channel_entries:
        return []
    per_ch = [(e["channel"].upper(), e, _level_curves(e["levels"], e["level_masses"])) for e in channel_entries]
    names = []
    for _, e, cv in per_ch:
        names += [lv["name"] for lv in e["levels"] if lv["name"] in cv and lv["name"] not in names]
    extra = next((e.get("extra_overlays") for _, e, _ in per_ch if e.get("extra_overlays") is not None), None)

    n_ch = len(per_ch)
    n_cols = min(2, n_ch) if n_ch <= 4 else 3
    n_rows = int(np.ceil(n_ch / n_cols))
    outputs = []
    for n, group in enumerate(_mass_sequence(names, extra), start=1):
        path = os.path.join(output_dir, f"{n:02d}_ALL_{'_vs_'.join(group)}.pdf")
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15 * n_cols, 12 * n_rows), squeeze=False)
        axes_flat = axes.flatten()
        for ax, (ch, e, cv) in zip(axes_flat, per_ch):
            _draw_mass_axes(ax, ch, e["xlim"], e["bins"], [cv[g] for g in group if g in cv], False,
                            lumi_pb, energy_tev)
        for ax in axes_flat[n_ch:]:
            ax.set_visible(False)
        plt.tight_layout()
        _finish_axes(fig, [(ax, False) for ax in axes_flat[:n_ch]])
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        outputs.append(path)
    print(f"[SUCCESS] {len(outputs)} PDFs de massa por etapa (todos os canais, {n_rows}x{n_cols}, linear) em: {output_dir}")
    return outputs


def _ylim_clear_of_text(ax, log, k0=1.3, step=0.1, k_max=3.0):
    """Folga em cima do eixo y dos plots de massa: sobe o topo ate as curvas nao baterem na legenda nem no nome do
    decaimento (com o cabecalho/legenda ja arrumados pelo _tidy_texts)."""
    lo, ymax = ax.get_ylim()[0], ax.dataLim.y1
    fig = ax.figure
    if not (0 < lo < ymax if log else lo < ymax):
        return None
    k = k0
    while True:
        ax.set_ylim(lo, lo * (ymax / lo) ** k if log else lo + (ymax - lo) * k)
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        if _tidy_texts(ax, renderer):
            fig.tight_layout()
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(renderer) for t in ax.texts if t.get_transform() is ax.transAxes]
        if ax.get_legend() is not None:
            boxes.append(ax.get_legend().get_window_extent(renderer))
        hit = False
        for patch in ax.patches:
            xy = patch.get_transform().transform(patch.get_path().vertices)
            xy = xy[np.isfinite(xy).all(axis=1)]
            for box in boxes:
                hit |= bool(((xy[:, 0] >= box.x0) & (xy[:, 0] <= box.x1) & (xy[:, 1] >= box.y0)).any())
        if not hit or k >= k_max:
            return k
        k = round(k + step, 2)


@_big_fonts
def plot_all_channels_mass_linear(channel_entries, output_dir, lumi_pb, energy_tev,
                                   out_name="MASS_LEVELS_ALL_CHANNELS.pdf"):
    """channel_entries: lista de dicts {"channel", "mass_branch", "xlim", "bins", "levels", "level_masses"} -- 1 por
    canal (4: KKK/PIPIPI/KPIK/KPIPI, os unicos com pipeline completo ate o momento)."""
    _apply_presentation_style()
    os.makedirs(output_dir, exist_ok=True)
    n = len(channel_entries)
    n_cols = min(2, n) if n <= 4 else 3
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15 * n_cols, 12 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for idx, entry in enumerate(channel_entries):
        ax = axes_flat[idx]
        channel = entry["channel"].upper()
        mass_branch = entry["mass_branch"]
        xmin, xmax = float(entry["xlim"][0]), float(entry["xlim"][1])
        bins = entry["bins"]
        levels = entry["levels"]
        level_masses = entry["level_masses"]

        for i, level in enumerate(levels):
            name, label = level["name"], level["label"]
            lvl = level_masses.get(name, {}).get("data")
            if lvl is None:
                continue
            _draw_level(ax, lvl, entry["xlim"], bins, i, label)

        ax.set_xlabel(_mass_xlabel(channel))
        ax.set_xlim(xmin, xmax)
        ax.set_ylabel("Density")
        ax.grid(False)
        _decay_text(ax, channel, x=0.05)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
        _mass_header(ax, lumi_pb, energy_tev)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    _finish_axes(fig, [(ax, False) for ax in axes_flat[:n]])
    out_path = os.path.join(output_dir, out_name)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] PDF (todos os canais, linear) salvo em: {out_path}")
    return out_path


def compute_cutflow(levels, level_masses):
    """Devolve lista de dicts, 1 por nivel: {"name", "label", "n_total", "n_signal"} (None/None se o nivel nao tiver
    dado ainda -- ver load_level_masses)."""
    stats = []
    for level in levels:
        name, label = level["name"], level["label"]
        lvl = level_masses.get(name, {}).get("data")
        if lvl is None:
            stats.append({"name": name, "label": label, "n_total": None, "n_signal": None})
            continue
        stats.append({"name": name, "label": label, "n_total": lvl["n_total"], "n_signal": lvl["n_signal"]})
    return stats


def plot_cutflow_table(channel, signal_region_mev, levels, level_masses, output_dir):
    """CUTFLOW_<CH>.pdf (+ CUTFLOW_<CH>.yaml): tabela (nao histograma) por nivel, com N before, N after, eficiencia
    da etapa e eficiencia ACUMULADA desde o Base (= N_after / N_base, ver utils_selections/cutflow.py) -- pro N
    total (dentro do range de massa do plot) e pro N na regiao de sinal."""
    _apply_presentation_style()
    channel_upper = channel.upper()
    os.makedirs(output_dir, exist_ok=True)
    stats = compute_cutflow(levels, level_masses)
    total_rows = stage_table([{"name": s["name"], "label": s["label"], "n": s["n_total"]} for s in stats])
    signal_rows = stage_table([{"name": s["name"], "label": s["label"], "n": s["n_signal"]} for s in stats])
    base_label = next((r["label"] for r in total_rows if r["n_after"] is not None), "-")

    with open(os.path.join(output_dir, f"CUTFLOW_{channel_upper}.yaml"), "w") as f:
        yaml.dump({"channel": channel_upper, "base": base_label,
                   "definition": "cumulative_efficiency = N_after / N_base",
                   "signal_region_mev": [float(signal_region_mev[0]), float(signal_region_mev[1])],
                   "total": total_rows, "signal_region": signal_rows}, f, default_flow_style=False, sort_keys=False)

    smin_mev, smax_mev = float(signal_region_mev[0]), float(signal_region_mev[1])
    sig = f"Signal\n({smin_mev:.0f}-{smax_mev:.0f})"
    col_labels = ["Stage", "N before", "N after", "Stage\neff.", "Cum.\neff.",
                  f"{sig}\nN before", f"{sig}\nN after", f"{sig}\nStage eff.", f"{sig}\nCum. eff."]

    def cells(r):
        n = lambda v: "-" if v is None else f"{v:,}"
        e = lambda v: "-" if v is None else f"{v:.4f}"
        return [n(r["n_before"]), n(r["n_after"]), e(r["stage_efficiency"]), e(r["cumulative_efficiency"])]

    rows = []
    for rt, rs in zip(total_rows, signal_rows):
        if rt["n_after"] is None:
            rows.append([rt["label"], "sem dado"] + ["-"] * 7)
        else:
            rows.append([rt["label"]] + cells(rt) + cells(rs))

    fig_h = 1.6 + 0.7 * len(rows)
    fig, ax = plt.subplots(figsize=(26, fig_h))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(16)
    tbl.auto_set_column_width(col=list(range(len(col_labels))))
    tbl.scale(1, 2.4)
    for j in range(len(col_labels)):
        cell = tbl[0, j]
        cell.set_text_props(fontweight="bold", color="white")
        cell.set_facecolor("#1A5276")
        cell.set_height(cell.get_height() * 1.8)
    for i in range(1, len(rows) + 1):
        color = "#EAF2F8" if i % 2 == 0 else "white"
        for j in range(len(col_labels)):
            tbl[i, j].set_facecolor(color)

    ax.set_title(f"{get_channel_decay_latex(channel_upper)}\nCutflow", fontsize=24, fontweight="bold", pad=24)
    ax.text(0.5, -0.02, f"Cum. eff. = N after / N base, base = {base_label} (1.0000). "
            f"Stage eff. = N after / N before.", transform=ax.transAxes, ha="center", va="top", fontsize=16)
    fig.tight_layout()
    out_path = os.path.join(output_dir, f"CUTFLOW_{channel_upper}.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] PDF (cutflow, {channel_upper}) salvo em: {out_path}")
    return out_path


def _stage_dalitz_levels(channel, results_root, dcfg, paths_config=None):
    """Dalitz dos niveis NAO gravados (base_sel, V_K) vindo da selecao acumulada
    (RESULTS_<CH>/base_sel/stage_dalitz_<CH>.yaml) -- so vale se a janela de massa/bins de la sao os do
    configs/dalitz/dalitz.yaml de agora (senao nao da pra reaproveitar o histograma)."""
    path = datasets.stage_dalitz_path(channel, results_root, paths_config)
    ch = channel.upper()
    if not os.path.exists(path):
        print(f"[AVISO] final_mass ({ch}): sem {path} -- os paineis de Dalitz dos niveis NAO gravados "
              f"(HLT1, HLT2, loose_sel, vertex+kine) saem vazios. Ele sai da etapa 'selection'.")
        return {}
    from .dalitz import bins_pair, channel_layout, dalitz_bins, data_dtf, sq_triplet
    with open(path, "r") as f:
        st = yaml.safe_load(f) or {}
    layout = channel_layout(ch, dcfg)
    fold = layout[1]
    # par do square Dalitz com que o histograma foi feito (arquivos antigos, sem a chave: o pair do dalitz.yaml)
    sq_now = sorted(sq_triplet(layout)[:2])
    sq_then = sorted(int(i) for i in (st.get("sq_pair") or layout[2][:2]))
    if sq_then != sq_now:
        print(f"[AVISO] {path} tem o square Dalitz do par {sq_then}, e o dalitz.yaml agora usa o {sq_now} -- os "
              f"paineis dos niveis NAO gravados (HLT1, HLT2, loose_sel, vertex+kine) saem vazios; refaca a etapa 'selection'.")
        return {}
    same = (abs(float(st.get("m_b_mev", -1)) - float(dcfg["m_b_mev"])) < 1e-9
            and abs(float(st.get("mass_window_mev", -1)) - float(dcfg["mass_window_mev"])) < 1e-9
            and bins_pair(st.get("bins_norm", -1)) == dalitz_bins(dcfg, "dalitz", fold, ch)
            and bins_pair(st.get("bins_sq", -1)) == dalitz_bins(dcfg, "square", fold, ch)
            and bool(st.get("data_mass_constraint", False)) == data_dtf(dcfg))
    if not same:
        print(f"[AVISO] {path} foi gerado com outra janela de massa/bins que o configs/dalitz/dalitz.yaml "
              f"atual -- refaca a etapa 'selection'.")
        return {}
    return st.get("levels") or {}


def plot_dalitz_levels_channel(channel, levels, results_root, output_dir, dalitz_config=None, paths_config=None):
    """DALITZ_LEVELS_<CH>_{1,2}.pdf (3 niveis cada) + DALITZ_LEVELS_<CH>_ALL.pdf (todos os niveis juntos)."""
    from .dalitz import DEFAULT_CONFIG, load_config, plot_dalitz_levels
    dcfg = load_config(dalitz_config or DEFAULT_CONFIG)
    stage_levels = _stage_dalitz_levels(channel, results_root, dcfg, paths_config)
    entries = []
    for lv in levels:
        check_level(channel.upper(), lv)
        paths = {kind: _level_files(channel.upper(), lv, kind, paths_config) for kind in ("data", "mc")}
        stage = stage_levels.get(stage_level_key(lv["stage"], paths_config)) if lv.get("stage") else None
        if stage:
            paths["stage"] = stage
        entries.append((lv["label"], paths))
    ch = channel.upper()
    out_paths = [os.path.join(output_dir, f"DALITZ_LEVELS_{ch}_{k}.pdf") for k in (1, 2)]
    all_path = os.path.join(output_dir, f"DALITZ_LEVELS_{ch}_ALL.pdf")
    return plot_dalitz_levels(channel, entries, out_paths, dcfg, all_path=all_path)


EFF_TABLE_NAME = "EFFICIENCY_TABLE_ALL_CHANNELS"

_EFF_REFERENCE = ("start", "base_sel")
_EFF_STAGE_LABELS = {"start": "Start", "base_sel": "Base selection", "jpsi_veto": "J/psi veto", "HLT1": "HLT1",
                     "loose_sel": "Ghost + ProbNN mu, e", "V_K": "Vertex + kinematics", "PID_LOOSE": "PID loose",
                     "PID_TIGHT": "PID tight", "VETO": "D0 veto"}
_EFF_COLS = ["Stage", "Cut", "MC\neff. / cum.", "BKG\neff. / cum."]
_EFF_COL_WIDTHS = [0.15, 0.45, 0.20, 0.20]
_EFF_LINES_PER_PAGE = 34
_EFF_COLOR_HEADER, _EFF_COLOR_TOTAL, _EFF_COLOR_ALT = "#1A5276", "#D6EAF8", "#F4F6F7"
_OP_FIRST_RE = re.compile(r"^\s*(<=|>=|==|!=|<|>)")
_LONG_FLOAT_RE = re.compile(r"-?\d+\.\d{5,}")
_ABS_WINDOW_RE = re.compile(r"^abs\(\s*([-+]?[\d.]+)\s*-\s*(\w+)\s*\)\s*(<=|>=|<|>)\s*([-+]?[\d.eE+-]+)$")
_SIMPLE_TERM_RE = re.compile(r"^(?P<var>[A-Za-z_]\w*)\s*(?P<op><=|>=|<|>)\s*(?P<val>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)$")


def _fmt_eff(v):
    if v is None:
        return "-"
    v = float(v)
    return f"{v:.4f}" if v == 0 or v >= 1e-3 else f"{v:.2e}"


def _fmt_pair(eff, cum):
    """'eficiencia / acumulada' numa celula so."""
    return f"{_fmt_eff(eff)} / {_fmt_eff(cum)}"


def _num(v):
    """Numero do corte sem zeros sobrando (1863.6600 -> 1863.66; 0.99996 fica)."""
    return f"{float(v):.6g}"


def _pretty_term(term):
    m = _ABS_WINDOW_RE.match(term)
    if m:
        return f"|{m.group(2)} - {_num(m.group(1))}| {m.group(3)} {_num(m.group(4))}"
    return _LONG_FLOAT_RE.sub(lambda x: _num(x.group()), term)


def _range_term(terms):
    """['x > a', 'x < b'] (mesma variavel) -> 'a < x < b'; senao None."""
    if len(terms) != 2:
        return None
    ms = [_SIMPLE_TERM_RE.match(t) for t in terms]
    if not all(ms) or ms[0].group("var") != ms[1].group("var"):
        return None
    lo = next((m for m in ms if m.group("op") in (">", ">=")), None)
    hi = next((m for m in ms if m.group("op") in ("<", "<=")), None)
    if lo is None or hi is None:
        return None
    flip = {">": "<", ">=": "<="}
    return f"{_num(lo.group('val'))} {flip[lo.group('op')]} {lo.group('var')} {hi.group('op')} {_num(hi.group('val'))}"


def _outside_term(terms):
    """['x < a', 'x > b'] (mesma variavel, a < b) -> 'x outside [a, b]' (janela do veto do D0); senao None."""
    if len(terms) != 2:
        return None
    ms = [_SIMPLE_TERM_RE.match(tidy_expression(t)) for t in terms]
    if not all(ms) or ms[0].group("var") != ms[1].group("var"):
        return None
    lo = next((m for m in ms if m.group("op") in ("<", "<=")), None)
    hi = next((m for m in ms if m.group("op") in (">", ">=")), None)
    if lo is None or hi is None or float(lo.group("val")) >= float(hi.group("val")):
        return None
    return f"{lo.group('var')} outside [{_num(lo.group('val'))}, {_num(hi.group('val'))}]"


def _pretty_cut(expr):
    """Expressao completa (nomes reais das branches) -> texto da celula: um termo por linha, com o && / || no fim da
    linha (cada variavel do OR do HLT aparece na sua linha); 'x > a && x < b' -> 'a < x < b';
    'x < a || x > b' (veto do D0) -> 'x outside [a, b]'."""
    expr = tidy_expression(str(expr))
    op, terms = "&&", [expr]
    for candidate in ("&&", "||"):
        parts = split_top_level(expr, candidate)
        if len(parts) > 1:
            op, terms = candidate, parts
            break
    if op == "&&":
        rng = _range_term(terms)
        if rng:
            return rng
        outs = [_outside_term(split_top_level(tidy_expression(t), "||")) for t in terms]
        if all(outs):
            return " &&\n".join(outs)
    else:
        out = _outside_term(terms)
        if out:
            return out
    out = []
    for term in terms:
        term = _pretty_term(tidy_expression(term))
        if term not in out:
            out.append(term)
    return f" {op}\n".join(out)


def _eff_cut_label(name, entry):
    """O corte como foi aplicado, com o nome real das branches ('expression' do final_efficiencies); resumo antigo,
    sem ela: refeito de nome + corte."""
    if entry.get("expression"):
        return _pretty_cut(entry["expression"])
    cut = str(entry.get("cut", ""))
    var = entry.get("variable") or name
    if _OP_FIRST_RE.match(cut):
        try:
            return _pretty_cut(cut_to_cpp(var, cut, {var}))
        except (KeyError, ValueError):
            return f"{var} {cut}"
    return _pretty_cut(cut)


def _channel_eff_rows(effs):
    """Linhas da tabela de um canal: {"stage", "cut", "eff_mc", "eff_bkg", "cum_mc", "cum_bkg", "n", "kind"} (kind."""
    cum = effs.get("CUMULATIVE") or {}
    by_kind = {k: {r["stage"]: r for r in (cum.get(k) or [])} for k in ("mc", "data", "data_sideband")}
    rows = []
    for r in cum.get("mc") or []:
        st = r["stage"]
        rmc, rdt, rsb = (by_kind[k].get(st, {}) for k in ("mc", "data", "data_sideband"))
        label = _EFF_STAGE_LABELS.get(st, st)
        n_stage = {"data": (rdt.get("n_before"), rdt.get("n_after")), "sb": (rsb.get("n_before"), rsb.get("n_after")),
                   "mc": (rmc.get("n_before"), rmc.get("n_after"))}
        if st in _EFF_REFERENCE:
            rows.append({"stage": label, "stage_key": st, "cut": "input of the selection (reference = 1)",
                         "eff_mc": None, "eff_bkg": None, "cum_mc": rmc.get("cumulative_efficiency"),
                         "cum_bkg": rsb.get("cumulative_efficiency"), "n": n_stage, "kind": "total"})
            continue
        section = effs.get(st) or {}
        prev = {}
        for name, e in section.items():
            if isinstance(e, dict) and "eff_mc" in e:
                n = {}
                for key, tag in (("data", "dt"), ("sb", "sb"), ("mc", "mc")):
                    after = e.get(f"n_acc_{tag}")
                    before = prev.get(key, e.get(f"n_total_{tag}"))
                    n[key] = (before, after)
                    prev[key] = after
                rows.append({"stage": label, "stage_key": st, "cut": _eff_cut_label(name, e),
                             "eff_mc": e.get("eff_mc"), "eff_bkg": e.get("eff_sb"),
                             "cum_mc": e.get("cumulative_eff_mc"), "cum_bkg": e.get("cumulative_eff_sb"),
                             "n": n, "kind": "cut"})
        rows.append({"stage": label, "stage_key": st, "cut": "stage total",
                     "eff_mc": rmc.get("stage_efficiency"), "eff_bkg": rsb.get("stage_efficiency"),
                     "cum_mc": rmc.get("cumulative_efficiency"), "cum_bkg": rsb.get("cumulative_efficiency"),
                     "n": n_stage, "kind": "total"})
    return rows


def _paginate(rows):
    """Paginas por numero de LINHAS de texto (corte do veto ocupa 2)."""
    pages, cur, used = [], [], 0
    for r in rows:
        nl = str(r["cut"]).count("\n") + 1
        if cur and used + nl > _EFF_LINES_PER_PAGE:
            pages.append(cur)
            cur, used = [], 0
        cur.append(r)
        used += nl
    if cur:
        pages.append(cur)
    return pages


def _channel_pages(pdf, ch, rows, title, col_labels, col_widths, cell_fn, footnote):
    """As paginas de um canal: etapa alterna o fundo, linhas de total em destaque."""
    pages = _paginate(rows)
    for k, page in enumerate(pages):
        cells, kinds, groups, grp, prev = [], [], [], -1, None
        for r in page:
            if r["stage"] != prev:
                grp += 1
            cells.append([r["stage"] if r["stage"] != prev else "", r["cut"]] + cell_fn(r))
            kinds.append(r["kind"])
            groups.append(grp)
            prev = r["stage"]
        cont = f"  ({k + 1}/{len(pages)})" if len(pages) > 1 else ""
        _draw_eff_table(pdf, f"{get_channel_decay_latex(ch)}\n{title}{cont}", col_labels, col_widths, cells,
                        kinds, groups, footnote)


def _draw_eff_table(pdf, title, col_labels, col_widths, cells, kinds, groups, footnote, fontsize=14):
    """Uma pagina: tabela no estilo do CUTFLOW_<CH>.pdf (cabecalho azul, linhas de total em destaque, etapas
    alternando o fundo)."""
    lines = [max(str(c).count("\n") + 1 for c in row) for row in cells]
    fig_h = 2.6 + 0.42 * (sum(lines) + 1.6)
    fig, ax = plt.subplots(figsize=(24, fig_h))
    ax.axis("off")
    tbl = ax.table(cellText=cells, colLabels=col_labels, colWidths=col_widths, loc="upper center",
                   cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    base_h = 1.0 / (sum(lines) + 1.6)
    for j in range(len(col_labels)):
        cell = tbl[0, j]
        cell.set_text_props(fontweight="bold", color="white")
        cell.set_facecolor(_EFF_COLOR_HEADER)
        cell.set_height(base_h * 1.6)
    for i, (kind, grp, nl) in enumerate(zip(kinds, groups, lines), start=1):
        for j in range(len(col_labels)):
            cell = tbl[i, j]
            cell.set_height(base_h * nl)
            if kind == "total":
                cell.set_facecolor(_EFF_COLOR_TOTAL)
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor(_EFF_COLOR_ALT if grp % 2 else "white")
    ax.set_title(title, fontsize=24, fontweight="bold", pad=18)
    fig.text(0.5, 0.15 / fig_h, footnote, ha="center", va="bottom", fontsize=14)
    fig.tight_layout(rect=(0, 0.9 / fig_h, 1, 1))
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _sb_text(sb):
    """Sideband do rodape: janela (lo, hi) ou limiar."""
    if isinstance(sb, (list, tuple)):
        return f"{sb[0]:.0f} < m < {sb[1]:.0f} MeV"
    return f"m > {sb:.0f} MeV"


_EFF_OVERVIEW_CH_PER_PAGE = 4


def _overview_cut_rows(tables, stages):
    """Linhas da visao geral corte a corte: [{"stage", "stage_key", "cut", "kind", "cells": {canal: linha}}], na
    ordem da selecao. Os cortes de todos os canais entram (o que um canal nao tem fica '-'); depois dos cortes de
    cada etapa, a linha 'stage total'."""
    out = []
    for st in stages:
        cuts, total = {}, None
        for ch, rows in tables.items():
            for r in rows:
                if r.get("stage_key") != st:
                    continue
                if r["kind"] == "total":
                    total = total or {"stage": _EFF_STAGE_LABELS.get(st, st), "stage_key": st, "cut": r["cut"],
                                      "kind": "total", "cells": {}}
                    total["cells"][ch] = r
                else:
                    entry = cuts.setdefault(r["cut"], {"stage": _EFF_STAGE_LABELS.get(st, st), "stage_key": st,
                                                       "cut": r["cut"], "kind": "cut", "cells": {}})
                    entry["cells"][ch] = r
        out += list(cuts.values()) + ([total] if total else [])
    return out


def _eff_overview_cut_pages(pdf, loaded, tables, missing, sideband_cut_mev):
    """Visao geral de TODOS os canais, CORTE A CORTE (nome real das branches), com o total de cada etapa em destaque.
    Cada celula: eficiencia do corte / acumulada."""
    rows = _overview_cut_rows(tables, _overview_stages(loaded))
    chans = list(loaded)
    chunks = [chans[i:i + _EFF_OVERVIEW_CH_PER_PAGE] for i in range(0, len(chans), _EFF_OVERVIEW_CH_PER_PAGE)]
    note = (f"Each cell: eff. / cum.   Eff. = that cut alone, on the input of its stage (stage total: the whole stage, "
            f"N_after / N_before).   Cum. = since the start (input of the selection, N_after / N_start).\nMC = signal "
            f"MC;  BKG = data sideband ({_sb_text(sideband_cut_mev)}).   '-' = cut not applied in that channel.")
    if missing:
        note += f"\nNo summary (RESULTS_<CH>/FINAL_SUMMARY/final_efficiencies_<CH>.yaml) for: {', '.join(missing)}"
    pages = _paginate(rows)
    n_pages = len(pages) * len(chunks)
    for k, chunk in enumerate(chunks):
        col_labels = ["Stage", "Cut"] + [f"{ch} {kind}\neff. / cum." for ch in chunk for kind in ("MC", "BKG")]
        num_w = 0.62 / (2 * len(chunk))
        for p, page in enumerate(pages):
            cells, kinds, groups, grp, prev = [], [], [], -1, None
            for r in page:
                if r["stage"] != prev:
                    grp += 1
                row = [r["stage"] if r["stage"] != prev else "", r["cut"]]
                for ch in chunk:
                    c = r["cells"].get(ch)
                    row += ([_fmt_pair(c["eff_mc"], c["cum_mc"]), _fmt_pair(c["eff_bkg"], c["cum_bkg"])]
                            if c else ["-", "-"])
                cells.append(row)
                kinds.append(r["kind"])
                groups.append(grp)
                prev = r["stage"]
            cont = f"  ({k * len(pages) + p + 1}/{n_pages})" if n_pages > 1 else ""
            _draw_eff_table(pdf, f"Selection efficiency of each cut - all channels{cont}", col_labels,
                            [0.10, 0.28] + [num_w] * (2 * len(chunk)), cells, kinds, groups, note, fontsize=12)


def _eff_overview_page(pdf, loaded, missing, sideband_cut_mev):
    """Por etapa, na ordem em que acontecem, e por canal."""
    stages = _overview_stages(loaded)
    chans = list(loaded)
    chunks = [chans[i:i + _EFF_OVERVIEW_CH_PER_PAGE] for i in range(0, len(chans), _EFF_OVERVIEW_CH_PER_PAGE)]
    note = (f"Each cell: stage / cum.   Stage = efficiency of that stage alone (N_after / N_before).   Cum. = "
            f"cumulative since the start (input of the selection, N_after / N_start).\nMC = signal MC;  "
            f"BKG = data sideband ({_sb_text(sideband_cut_mev)}).")
    if missing:
        note += f"\nNo summary (RESULTS_<CH>/FINAL_SUMMARY/final_efficiencies_<CH>.yaml) for: {', '.join(missing)}"
    for k, chunk in enumerate(chunks):
        col_labels = ["Stage"] + [f"{ch} {kind}\nstage / cum." for ch in chunk for kind in ("MC", "BKG")]
        cells = []
        for st in stages:
            row = [_EFF_STAGE_LABELS.get(st, st)]
            for ch in chunk:
                cum = loaded[ch].get("CUMULATIVE") or {}
                for kind in ("mc", "data_sideband"):
                    r = next((r for r in cum.get(kind) or [] if r["stage"] == st), None)
                    row.append(_fmt_pair(r.get("stage_efficiency"), r.get("cumulative_efficiency")) if r else "-")
            cells.append(row)
        width = 1.0 / (1.4 + 2 * len(chunk))
        cont = f"  ({k + 1}/{len(chunks)})" if len(chunks) > 1 else ""
        _draw_eff_table(pdf, f"Selection efficiency per stage - all channels{cont}", col_labels,
                        [1.4 * width] + [width] * (2 * len(chunk)), cells, ["cut"] * len(cells),
                        list(range(len(cells))), note)


def _overview_stages(loaded):
    """Etapas da tabela CUMULATIVE de todos os canais, na ordem em que acontecem (a do configs/paths.yaml, gravada
    pelo resumo final de cada canal)."""
    return list(dict.fromkeys(r["stage"] for e in loaded.values()
                              for r in ((e.get("CUMULATIVE") or {}).get("mc") or [])))


def _section_page(pdf, title, text):
    """Pagina de abertura de uma secao do PDF."""
    fig = plt.figure(figsize=(24, 8))
    fig.text(0.5, 0.62, title, ha="center", va="center", fontsize=44, fontweight="bold", color=_EFF_COLOR_HEADER)
    fig.text(0.5, 0.36, text, ha="center", va="center", fontsize=22, wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def _eff_quick_page(pdf, loaded, missing, sideband_cut_mev):
    """Primeira pagina: todos os canais numa tabela so, uma linha por canal, com a eficiencia de cada etapa e a total
    (sinal MC / sideband)."""
    stages = [st for st in _overview_stages(loaded) if st not in _EFF_REFERENCE]
    cells = []
    for ch, effs in loaded.items():
        cum = effs.get("CUMULATIVE") or {}
        row = [get_channel_decay_latex(ch)]
        for st in stages:
            r_mc, r_sb = (next((r for r in cum.get(k) or [] if r["stage"] == st), None) for k in ("mc", "data_sideband"))
            row.append("-" if r_mc is None else _fmt_pair(r_mc.get("stage_efficiency"),
                                                          (r_sb or {}).get("stage_efficiency")))
        tot = effs.get("TOTAL") or {}
        last = {k: ((cum.get(k) or [{}])[-1]).get("cumulative_efficiency") for k in ("mc", "data_sideband")}
        row.append(_fmt_pair(tot.get("eff_total_mc", last["mc"]), tot.get("eff_total_sb", last["data_sideband"])))
        cells.append(row)
    labels = ["Channel"] + [f"{_EFF_STAGE_LABELS.get(st, st)}\nMC / BKG" for st in stages] + ["Total\nMC / BKG"]
    w = 1.0 / (2.0 + len(stages) + 1)
    note = (f"Each cell: efficiency of the stage alone (N_after / N_before), signal MC / data sideband "
            f"({_sb_text(sideband_cut_mev)}).   Total = whole selection (N_final / N_start).   "
            f"'-' = stage not applied in that channel.")
    if missing:
        note += f"\nNo summary (RESULTS_<CH>/FINAL_SUMMARY/final_efficiencies_<CH>.yaml) for: {', '.join(missing)}"
    _draw_eff_table(pdf, "Selection efficiency - all channels", labels, [2.0 * w] + [w] * (len(stages) + 1), cells,
                    ["cut"] * len(cells), list(range(len(cells))), note, fontsize=16)


def plot_efficiency_table_all_channels(channels, results_root=".", output_dir="final_mass", sideband_cut_mev=5500):
    """EFFICIENCY_TABLE_ALL_CHANNELS.pdf + .yaml em output_dir (ver o cabecalho desta secao)."""
    _apply_presentation_style()
    os.makedirs(output_dir, exist_ok=True)
    loaded, missing = {}, []
    for ch in dict.fromkeys(c.upper() for c in channels):
        path = os.path.join(results_root, f"RESULTS_{ch}", "FINAL_SUMMARY", f"final_efficiencies_{ch}.yaml")
        if not os.path.exists(path):
            missing.append(ch)
            continue
        with open(path, "r") as f:
            effs = yaml.safe_load(f) or {}
        if not (effs.get("CUMULATIVE") or {}).get("mc"):
            print(f"[AVISO] {path} sem a tabela CUMULATIVE -- resumo antigo, rode o veto (ou "
                  f"python steps/step6_final_summary.py --channel {ch}) pra refazer. Canal pulado.")
            missing.append(ch)
            continue
        loaded[ch] = effs
    if not loaded:
        print("[AVISO] Nenhum final_efficiencies_<CH>.yaml encontrado -- tabela de eficiencias nao gerada "
              "(o resumo final sai no fim do veto).")
        return None

    footnote = (f"Each cell: eff. / cum.   Eff. = that cut alone, on the input of its stage.   Cum. = after this "
                f"cut and all the previous ones, since the start (input of the selection, N_after / N_start)."
                f"\nMC = signal MC;  BKG = data sideband ({_sb_text(sideband_cut_mev)}).   Stage total = whole "
                f"stage (N_after / N_before).")
    tables = {ch: _channel_eff_rows(e) for ch, e in loaded.items()}
    pdf_path = os.path.join(output_dir, f"{EFF_TABLE_NAME}.pdf")
    with PdfPages(pdf_path) as pdf:
        _eff_quick_page(pdf, loaded, missing, sideband_cut_mev)
        _eff_overview_page(pdf, loaded, missing, sideband_cut_mev)
        _eff_overview_cut_pages(pdf, loaded, tables, missing, sideband_cut_mev)
        for ch, rows in tables.items():
            _channel_pages(pdf, ch, rows, "Efficiency of each applied cut", _EFF_COLS, _EFF_COL_WIDTHS,
                           lambda r: [_fmt_pair(r["eff_mc"], r["cum_mc"]), _fmt_pair(r["eff_bkg"], r["cum_bkg"])],
                           footnote)

    yaml_path = os.path.join(output_dir, f"{EFF_TABLE_NAME}.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump({"definition": {"eff": "that cut alone, on the input of its stage",
                                  "cum": "cumulative since the start = input of the selection (N_after / N_start)",
                                  "n": "{data, sb, mc}: [N before, N after] the cut",
                                  "bkg": f"data sideband, {_sb_text(sideband_cut_mev)}"},
                   "missing_channels": missing,
                   "channels": {ch: [{k: (v.replace("\n", " ")
                                          if k in ("stage", "cut") and isinstance(v, str)
                                          else ({t: list(x) for t, x in v.items()} if k == "n" else v))
                                      for k, v in r.items()} for r in rows]
                                for ch, rows in tables.items()}},
                  f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    print(f"[SUCCESS] Tabela de eficiencias ({', '.join(loaded)}) salva em: {pdf_path} (+ {yaml_path})")
    return pdf_path
