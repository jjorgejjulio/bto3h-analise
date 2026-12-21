"""Dalitz plots: dado = Dalitz normal, MC = square Dalitz; massas de dois corpos sem DTF (configs/dalitz/dalitz.yaml)."""

import itertools
import os
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot
import yaml
from matplotlib.colors import LogNorm
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from . import channels as chreg
from . import masses as native_masses
from .common import CHANNEL_COMPOSITION
from .plotting import grid_header, header

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "configs", "dalitz", "dalitz.yaml")


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def bins_pair(value):
    """Bins do YAML -> (nx, ny): [x, y], ou um numero so (os 2 eixos iguais, o formato antigo)."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"configs/dalitz/dalitz.yaml: bins {value} -- use [x, y] ou um numero so")
        return int(value[0]), int(value[1])
    return int(value), int(value)


def dalitz_bins(dcfg, kind, fold=False, channel=None):
    """(nx, ny) do Dalitz: kind "dalitz" (normal, dado) ou "square" (SDP, MC). channels.<CH>.bins_* do dalitz.yaml
    troca os bins so daquele canal."""
    base = "bins_norm" if kind == "dalitz" else "bins_sq"
    spec = ((dcfg.get("channels") or {}).get(str(channel).upper()) or {}) if channel else {}
    for key in ([f"{base}_folded"] if fold else []) + [base]:
        if spec.get(key) is not None:
            nx, ny = bins_pair(spec[key])
            return (nx, max(1, ny // 2)) if fold and kind == "square" and key == base else (nx, ny)
    if fold and dcfg.get(f"{base}_folded") is not None:
        return bins_pair(dcfg[f"{base}_folded"])
    nx, ny = bins_pair(dcfg[base])
    if fold and kind == "square":
        ny = max(1, ny // 2)
    return nx, ny


def add_symdp_vars_to_df(df, var1, var2):
    """Add symmetric Dalitz plot variables to the DataFrame."""
    symdp = np.random.rand(len(df)) < 0.5
    var1_new, var2_new = df[var1].copy(), df[var2].copy()
    var1_new[symdp], var2_new[symdp] = df[var2][symdp], df[var1][symdp]
    df[f"{var1}_SYM"], df[f"{var2}_SYM"] = var1_new, var2_new
    return df


def add_symsqdp_var_to_df(df, var1):
    df = df.copy()
    symdp = np.random.rand(len(df)) < 0.5
    df[f"{var1}_SYM"] = np.where(symdp, df[var1], 1 - df[var1])
    return df


def add_folded_vars_to_df(df, var1, var2, name_low, name_high):
    """Cria variaveis ordenadas (low/high) a partir de duas colunas."""
    v1, v2 = df[var1], df[var2]
    df[name_low] = np.where(v1 < v2, v1, v2)
    df[name_high] = np.where(v1 < v2, v2, v1)
    return df


def calculate_kinematics(s12, s13, mP, m1, m2, m3):
    """m' do par (1, 2) e theta' = angulo entre a particula 3 e a 1 no referencial de repouso do par (1, 2), com
    s13 = m^2(1, 3). Vale tambem para 1 e 2 de especies diferentes (KPIK: par pi+ K-)."""
    m12 = np.sqrt(s12)
    mMin, mMax = m1 + m2, mP - m3

    x = 2.0 * (m12 - mMin) / (mMax - mMin) - 1.0
    mPrime = np.arccos(np.clip(x, -1.0, 1.0)) / np.pi

    E1 = (s12 + m1**2 - m2**2) / (2.0 * m12)
    E3 = (mP**2 - s12 - m3**2) / (2.0 * m12)

    lam1 = np.maximum(s12**2 + m1**4 + m2**4 - 2*(s12*m1**2 + s12*m2**2 + m1**2*m2**2), 0)
    lam2 = np.maximum(mP**4 + s12**2 + m3**4 - 2*(mP**2*s12 + mP**2*m3**2 + s12*m3**2), 0)

    pstar, qstar = np.sqrt(lam1) / (2.0 * m12), np.sqrt(lam2) / (2.0 * m12)

    cosT_raw = (s13 - m3**2 - m1**2 - 2.0 * E3 * E1) / (-2.0 * pstar * qstar)
    thetaPrime = np.arccos(np.clip(cosT_raw, -1.0, 1.0)) / np.pi

    J = (2.0 * np.pi**2 * (mMax - mMin) * pstar * qstar * m12 * np.sin(np.pi * mPrime) * np.sin(np.pi * thetaPrime))

    return mPrime, thetaPrime, J, cosT_raw


def _s(i, j):
    return f"s{min(i, j)}{max(i, j)}"


def _dtf_options(dcfg):
    o = (dcfg or {}).get("data_mass_constraint") or {}
    if not isinstance(o, dict):
        o = {"enabled": bool(o)}
    return {"enabled": bool(o.get("enabled", False)), "res_a": float(o.get("res_a", 5e-3)),
            "res_b_per_gev": float(o.get("res_b_per_gev", 2.5e-5)), "iterations": int(o.get("iterations", 20))}


def data_dtf(dcfg):
    """True se o Dalitz do dado usa os momentos com m(hhh) = m_B (dalitz.yaml: data_mass_constraint)."""
    return _dtf_options(dcfg)["enabled"]


def constrain_mass(p, masses, m_b, dcfg=None):
    """Momentos {i: (N, 3)} [MeV] com m(hhh) = m_b: p_i -> a_i p_i (direcao fixa), minimo de sum (a_i - 1)^2 / sigma_i^2
    com sigma_i = res_a + res_b_per_gev * p_i[GeV] (multiplicador de Lagrange, vinculo linearizado e iterado)."""
    o = _dtf_options(dcfg)
    P0 = np.stack([np.asarray(p[i], float) for i in (1, 2, 3)], axis=1)
    m2 = np.asarray(masses, float) ** 2
    pp = (P0 ** 2).sum(-1)
    V = (o["res_a"] + o["res_b_per_gev"] * np.sqrt(pp) / 1e3) ** 2
    a = np.ones_like(pp)
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(o["iterations"]):
            E = np.sqrt(m2 + a ** 2 * pp)
            P = (a[..., None] * P0).sum(1)
            f = E.sum(1) ** 2 - (P ** 2).sum(-1) - float(m_b) ** 2
            g = 2.0 * (E.sum(1)[:, None] * a * pp / E - np.einsum("nk,nik->ni", P, P0))
            lam = (f + (g * (1.0 - a)).sum(1)) / (V * g ** 2).sum(1)
            a = 1.0 - lam[:, None] * V * g
    return {i: a[:, i - 1, None] * P0[:, i - 1] for i in (1, 2, 3)}


def _pair_s_from_momenta(p, masses):
    """{(i, j): s_ij [MeV^2]} dos momentos {i: (N, 3)} com as massas da hipotese."""
    m = dict(zip((1, 2, 3), masses))
    E = {i: np.sqrt((p[i] ** 2).sum(1) + m[i] ** 2) for i in (1, 2, 3)}
    return {(i, j): (E[i] + E[j]) ** 2 - ((p[i] + p[j]) ** 2).sum(1) for i, j in ((1, 2), (1, 3), (2, 3))}


NORM_SCALE = 1e-6
_NORM_UNIT = r" [GeV$^2/c^4$]"
_SPECIES_RANK = {"K": 0, "PI": 1, "P": 2}


def _pair_tex(channel, i, j):
    """'K^{+}\\pi^{-}' das posicoes i, j do canal (carga relativa a do B+: + = mesmo sinal)."""
    ch = chreg.get(channel)

    def one(k):
        sp, q = ch.species[k - 1], ch.charges[k - 1]
        if sp == "P":
            return "p" if q > 0 else r"\bar{p}"
        return chreg.LATEX_SPECIES[sp] + ("^{+}" if q > 0 else "^{-}")
    return "".join(one(k) for k in sorted((i, j), key=lambda k: (_SPECIES_RANK[ch.species[k - 1]], -ch.charges[k - 1])))


def norm_pairs(layout, channel):
    """((i, j) do eixo x, (i, j) do eixo y) do Dalitz normal SEM fold."""
    _, _, (a, b, c), _ = layout
    q = chreg.get(channel).charges
    x = tuple(sorted((a, b)))
    opposite = [(i, j) for i, j in ((1, 2), (1, 3), (2, 3)) if q[i - 1] != q[j - 1] and (i, j) != x]
    if q[a - 1] == q[b - 1] or not opposite:
        return tuple(sorted((a, c))), tuple(sorted((b, c)))
    return x, opposite[0]


def _pair_range(i, j, m, mb):
    """Limites cinematicos de s_ij (MeV^2): (m_i + m_j)^2 ate (m_B - m_k)^2."""
    k = ({1, 2, 3} - {i, j}).pop()
    return (m[i] + m[j]) ** 2, (mb - m[k]) ** 2


def norm_ranges(layout, channel, dcfg):
    """Eixos do Dalitz normal (MeV^2), de 0 ate o limite cinematico com a maior massa do B da janela."""
    sym, fold, (a, b, c), masses = layout
    m = dict(zip((1, 2, 3), masses))
    mb_max = float(dcfg["m_b_mev"]) + float(dcfg["mass_window_mev"])
    if fold:
        total = mb_max ** 2 + sum(x ** 2 for x in masses)
        return (0.0, (total - (m[a] + m[b]) ** 2) / 2.0), (0.0, (mb_max - min(m[a], m[b])) ** 2)
    (xi, xj), (yi, yj) = norm_pairs(layout, channel)
    return (0.0, _pair_range(xi, xj, m, mb_max)[1]), (0.0, _pair_range(yi, yj, m, mb_max)[1])


def square_ranges(layout):
    return (0.0, 1.0), ((0.0, 0.5) if layout[1] else (0.0, 1.0))


def style_axes(ax, kind, layout, channel, dcfg, fs=40):
    """Eixos a partir do 0, numeros a cada tick_gev2 (Dalitz normal) e paineis quadrados."""
    if kind == "square":
        xr, yr = square_ranges(layout)
        step_x, step_y = 0.2, (0.1 if layout[1] else 0.2)
    else:
        xr, yr = (tuple(v * NORM_SCALE for v in r) for r in norm_ranges(layout, channel, dcfg))
        step_x = step_y = float(dcfg.get("tick_gev2", 5.0))
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    for axis, step in ((ax.xaxis, step_x), (ax.yaxis, step_y)):
        axis.set_major_locator(MultipleLocator(step))
        axis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_box_aspect(1)
    ax.tick_params(axis="both", which="major", labelsize=fs)


class Layout(tuple):
    """(sym, fold, (a, b, c), (m1, m2, m3)); .sq = (a, b, c) do square Dalitz: m' do par (a, b) e theta' = angulo
    entre c e a no repouso de (a, b). Vem do sq_pair do dalitz.yaml (padrao: o pair)."""
    sq = None


def sq_triplet(layout):
    """(a, b, c) do square Dalitz do layout."""
    return getattr(layout, "sq", None) or layout[2]


def channel_layout(channel, dcfg):
    """(sym, fold, (a, b, c), (m1, m2, m3)) de dcfg["channels"][CH], com .sq = (a, b, c) do square Dalitz."""
    ch = channel.upper()
    spec = (dcfg.get("channels") or {}).get(ch)
    if spec is None:
        raise KeyError(f"configs/dalitz/dalitz.yaml: canal {ch} sem entrada em 'channels'")
    comp = CHANNEL_COMPOSITION[ch]
    a, b = (int(i) for i in spec["pair"])
    if a == b or not {a, b} <= {1, 2, 3}:
        raise ValueError(f"dalitz.yaml: {ch} pair {spec['pair']} invalido (2 posicoes diferentes entre 1 e 3)")
    if comp[a - 1] != comp[b - 1]:
        raise ValueError(f"dalitz.yaml: {ch} pair {spec['pair']} nao e de mesma especie ({comp})")
    sym, fold = bool(spec.get("sym", False)), bool(spec.get("fold", False))
    if sym and (a, b) not in chreg.get(ch).identical_pairs and (b, a) not in chreg.get(ch).identical_pairs:
        raise ValueError(f"dalitz.yaml: {ch} sym: true no par {spec['pair']}, que NAO e de particulas identicas "
                         f"(pares identicos de {ch}: {list(chreg.get(ch).identical_pairs) or 'nenhum'})")
    if fold and not sym:
        raise ValueError(f"dalitz.yaml: {ch} com fold: true e sym: false (o folded vem da simetrizacao)")
    c = ({1, 2, 3} - {a, b}).pop()
    masses = tuple(float(dcfg["particle_mass_mev"][sp]) for sp in comp)
    sa, sb = (int(i) for i in (spec.get("sq_pair") or spec["pair"]))
    if sa == sb or not {sa, sb} <= {1, 2, 3}:
        raise ValueError(f"dalitz.yaml: {ch} sq_pair {spec.get('sq_pair')} invalido (2 posicoes diferentes entre 1 e 3)")
    if sym and {sa, sb} != {a, b}:
        raise ValueError(f"dalitz.yaml: {ch} com sym: true precisa do sq_pair igual ao pair")
    layout = Layout((sym, fold, (a, b, c), masses))
    layout.sq = (sa, sb, ({1, 2, 3} - {sa, sb}).pop())
    return layout


def dalitz_axes(layout, channel):
    """((x, y, xlabel, ylabel) do Dalitz normal, (x, y, xlabel, ylabel) do SDP)."""
    sym, fold, (a, b, c), _ = layout
    sa, sb, _sc = sq_triplet(layout)
    pair = _s(sa, sb)[1:]
    m2 = lambda i, j, tag="": rf"$m^2_{{\rm {tag}}}({_pair_tex(channel, i, j)})$" if tag else rf"$m^2({_pair_tex(channel, i, j)})$"
    if fold:
        norm = ("s_low", "s_high", m2(a, c, "low") + _NORM_UNIT, m2(a, c, "high") + _NORM_UNIT)
        sq = ("mP", "tP_FOLDED", r"$m'$", r"$\theta'_{SYM}$")
    elif sym:
        norm = (f"{_s(a, c)}_SYM", f"{_s(b, c)}_SYM", m2(a, c) + _NORM_UNIT, m2(b, c) + _NORM_UNIT)
        sq = ("mP", "tP_SYM", rf"$m'_{{{pair}}}$", r"$\theta'_{SYM}$")
    else:
        (xi, xj), (yi, yj) = norm_pairs(layout, channel)
        norm = (_s(xi, xj), _s(yi, yj), m2(xi, xj) + _NORM_UNIT, m2(yi, yj) + _NORM_UNIT)
        sq = ("mP", "tP", rf"$m'_{{{pair}}}$", r"$\theta'$")
    return norm, sq


def plot_type_for(sample):
    """Regra da referencia: MC -> 'square' (so SDP), dado -> 'dalitz' (so Dalitz normal)."""
    return "square" if sample == "mc" else "dalitz"


def _tree_key(f, tree_name):
    if tree_name in f:
        return tree_name
    keys = [k.split(";")[0] for k in f.keys() if k.split(";")[0].endswith("DecayTree")]
    return keys[0] if keys else tree_name


def process_dataset(filepath, tree_name, col_m12, col_m23, col_m13, col_bmass, m_b, mass_window, layout,
                    MeV_to_GeV=1.0, extra_cols=(), step_size="200 MB", bmass_MeV_to_GeV=None, dtf=None):
    """Os MESMOS passos do codigo de referencia (agora em MeV, fator de unidade 1). dtf = dalitz.yaml: s_ij dos
    momentos com m(hhh) = m_b (constrain_mass), janela de massa na massa sem vinculo."""
    sym, fold, (a, b, c), masses = layout
    m = dict(zip((1, 2, 3), masses))
    unit = {col_m12: MeV_to_GeV, col_m23: MeV_to_GeV, col_m13: MeV_to_GeV,
            col_bmass: MeV_to_GeV if bmass_MeV_to_GeV is None else bmass_MeV_to_GeV}
    try:
        parts = []
        with uproot.open(filepath) as f:
            tree = f[_tree_key(f, tree_name)]
            if col_bmass not in tree.keys():
                raise KeyError(f"sem a coluna de massa do B '{col_bmass}' (o corte de massa e obrigatorio)")
            mom = list(MOMENTA) if dtf else []
            missing = [c_ for c_ in mom if c_ not in tree.keys()]
            if missing:
                raise KeyError(f"sem os momentos {missing}")
            valid = [col for col in dict.fromkeys(list(unit) + list(extra_cols) + mom) if col in tree.keys()]
            for arrs in tree.iterate(valid, library="np", step_size=step_size):
                df = pd.DataFrame(arrs)
                for col, u in unit.items():
                    if col in df.columns:
                        df[col] = df[col] / u
                bm = df[col_bmass].to_numpy(float)
                if dtf:
                    p = {i: np.column_stack([df[f"p{i}_P{x}"].to_numpy(float) for x in "XYZ"]) for i in (1, 2, 3)}
                    s_ = _pair_s_from_momenta(constrain_mass(p, masses, m_b, dtf), masses)
                    df["s12"], df["s13"], df["s23"] = s_[(1, 2)], s_[(1, 3)], s_[(2, 3)]
                    df["_bm_kin"] = float(m_b)
                else:
                    df["s12"], df["s13"], df["s23"] = df[col_m12]**2, df[col_m13]**2, df[col_m23]**2
                    df["_bm_kin"] = bm
                keep = (bm > (m_b - mass_window)) & (bm < (m_b + mass_window))
                bk = df["_bm_kin"].to_numpy(float)
                for i, j, k in ((1, 2, 3), (1, 3, 2), (2, 3, 1)):
                    s = df[f"s{i}{j}"].to_numpy()
                    keep &= (s > (m[i] + m[j])**2) & (s < (bk - m[k])**2)
                parts.append(df[keep])
        if not parts:
            return None
        df = pd.concat(parts, ignore_index=True)

        v1, v2, fixed = _s(a, c), _s(b, c), _s(a, b)
        if sym:
            df = add_symdp_vars_to_df(df, v1, v2)
            df[f"{fixed}_SYM"] = df[fixed]
            if fold:
                df = add_folded_vars_to_df(df, f"{v1}_SYM", f"{v2}_SYM", "s_low", "s_high")
        sa, sb, sc = sq_triplet(layout)
        mP, tP, J, cosT_raw = calculate_kinematics(df[_s(sa, sb)].to_numpy(), df[_s(sa, sc)].to_numpy(),
                                                   df["_bm_kin"].to_numpy(float), m[sa], m[sb], m[sc])
        df["mP"], df["tP"], df["J"], df["cosT_raw"] = mP, tP, J, cosT_raw

        if sym:
            df = add_symsqdp_var_to_df(df, "tP")
            if fold:
                df["tP_FOLDED"] = np.where(df["tP_SYM"] > 0.5, 1 - df["tP_SYM"], df["tP_SYM"])

        df = df[(df["cosT_raw"] >= -1.0) & (df["cosT_raw"] <= 1.0)].copy()
        return df

    except Exception as e:
        print(f"Erro ao processar {filepath}: {e}")
        return None


def _sample_files(path):
    """Arquivo, padrao glob (l5_data_KKK__*.root) ou lista -> lista de arquivos que existem."""
    import glob as _glob
    paths = path if isinstance(path, (list, tuple)) else [path]
    out = []
    for p in paths:
        if p:
            out += sorted(_glob.glob(p)) if any(ch in str(p) for ch in "*?[") else ([p] if os.path.exists(p) else [])
    return out


def read_sample(path, channel, sample, dcfg, extra_cols=(), dtf=False):
    """process_dataset com as colunas/unidades de dcfg["columns"][sample] ({CH} = canal) e o layout do canal; dtf=True
    (so faz efeito com data_mass_constraint ligado no dalitz.yaml): s_ij dos momentos com m(hhh) = m_B."""
    files = _sample_files(path)
    if not files:
        print(f"[AVISO] Dalitz ({channel}/{sample}): arquivo nao encontrado ({path}) -- painel vazio.")
        return None
    ch = channel.upper()
    cc, unit, bunit = _sample_columns(dcfg, sample, ch)
    use_dtf = dcfg if (dtf and data_dtf(dcfg)) else None
    parts = [process_dataset(f, dcfg.get("tree_name", "DecayTree"), cc["m12"], cc["m23"], cc["m13"], cc["bmass"],
                             float(dcfg["m_b_mev"]), float(dcfg["mass_window_mev"]), channel_layout(ch, dcfg),
                             MeV_to_GeV=unit, extra_cols=extra_cols, bmass_MeV_to_GeV=bunit, dtf=use_dtf)
             for f in files]
    parts = [p for p in parts if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else None


@contextmanager
def reference_style():
    """hep.style.LHCb + sans-serif, como na referencia -- num contexto, pra nao mudar o estilo dos outros plots do
    mesmo processo."""
    import mplhep as hep
    with plt.style.context(hep.style.LHCb), \
            plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]}):
        yield


def plot_2d_distributions(ax_sq, ax_norm, df, label, bins_sq, bins_norm, sample, plot_type, layout, channel,
                          dcfg=None):
    dcfg = dcfg or load_config()
    pesos = df['J'] if sample == 'mc' else None
    (x_n, y_n, xl_n, yl_n), (x_s, y_s, xl_s, yl_s) = dalitz_axes(layout, channel)
    rn = [tuple(v * NORM_SCALE for v in r) for r in norm_ranges(layout, channel, dcfg)]

    if plot_type == 'square' and ax_sq is not None:
        im1 = ax_sq.hist2d(
            df[x_s], df[y_s],
            bins=list(bins_pair(bins_sq)),
            range=list(square_ranges(layout)),
            cmap='viridis',
            norm=LogNorm()
        )

        cbar1 = plt.colorbar(im1[3], ax=ax_sq)
        cbar1.ax.tick_params(labelsize=40)

        ax_sq.set_title(label + " (SDP)", fontsize=40)
        ax_sq.set_xlabel(xl_s, fontsize=40)
        ax_sq.set_ylabel(yl_s, fontsize=40)
        style_axes(ax_sq, "square", layout, channel, dcfg)

    if plot_type == 'dalitz' and ax_norm is not None:
        im2 = ax_norm.hist2d(
            df[x_n] * NORM_SCALE, df[y_n] * NORM_SCALE,
            bins=list(bins_pair(bins_norm)),
            range=rn,
            cmap='viridis',
            norm=LogNorm(),
            weights=pesos
        )

        cbar2 = plt.colorbar(im2[3], ax=ax_norm)
        cbar2.ax.tick_params(labelsize=40)

        ax_norm.set_title(label + " (Dalitz)", fontsize=40)
        ax_norm.set_xlabel(xl_n, fontsize=45)
        ax_norm.set_ylabel(yl_n, fontsize=45)
        style_axes(ax_norm, "dalitz", layout, channel, dcfg)


def plot_2d_difference(ax, df_all, df_sel, label, bins, plot_type, layout, channel, dcfg=None):
    """Mesmo painel de plot_2d_distributions, com H(df_all) - H(df_sel) nos MESMOS bins (os de df_all)."""
    dcfg = dcfg or load_config()
    (x_n, y_n, xl_n, yl_n), (x_s, y_s, xl_s, yl_s) = dalitz_axes(layout, channel)
    if plot_type == "square":
        x, y, xl, yl, tag, fs, k = x_s, y_s, xl_s, yl_s, " (SDP)", 40, 1.0
        rng = list(square_ranges(layout))
    else:
        x, y, xl, yl, tag, fs, k = x_n, y_n, xl_n, yl_n, " (Dalitz)", 45, NORM_SCALE
        rng = [tuple(v * NORM_SCALE for v in r) for r in norm_ranges(layout, channel, dcfg)]
    h_all, xe, ye = np.histogram2d(df_all[x] * k, df_all[y] * k, bins=list(bins_pair(bins)), range=rng)
    h_sel, _, _ = np.histogram2d(df_sel[x] * k, df_sel[y] * k, bins=[xe, ye])
    diff = np.ma.masked_less_equal(h_all - h_sel, 0)
    if diff.count():
        mesh = ax.pcolormesh(xe, ye, diff.T, cmap="viridis", norm=LogNorm())
        cbar = plt.colorbar(mesh, ax=ax)
        cbar.ax.tick_params(labelsize=40)
    else:
        ax.text(0.5, 0.5, "no events removed", transform=ax.transAxes, ha="center", va="center", fontsize=40)
    ax.set_title(label + tag, fontsize=40)
    ax.set_xlabel(xl, fontsize=fs)
    ax.set_ylabel(yl, fontsize=fs)
    style_axes(ax, plot_type, layout, channel, dcfg, fs)


_CPP_HELPERS = r"""
#include <array>
#include <cmath>
namespace ffdz {
  inline double clip1(double x) { return x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x); }
  inline double mprime(double s12, double m1, double m2, double m3, double mP) {
    double m12 = std::sqrt(s12), mMin = m1 + m2, mMax = mP - m3;
    double x = 2.0 * (m12 - mMin) / (mMax - mMin) - 1.0;
    return std::acos(clip1(x)) / 3.14159265358979323846;
  }
  inline double costheta(double s12, double s13, double m1, double m2, double m3, double mP) {
    double m12 = std::sqrt(s12);
    double E1 = (s12 + m1 * m1 - m2 * m2) / (2.0 * m12);
    double E3 = (mP * mP - s12 - m3 * m3) / (2.0 * m12);
    double lam1 = s12 * s12 + std::pow(m1, 4) + std::pow(m2, 4)
                  - 2.0 * (s12 * m1 * m1 + s12 * m2 * m2 + m1 * m1 * m2 * m2);
    double lam2 = std::pow(mP, 4) + s12 * s12 + std::pow(m3, 4)
                  - 2.0 * (mP * mP * s12 + mP * mP * m3 * m3 + s12 * m3 * m3);
    if (lam1 < 0.0) lam1 = 0.0;
    if (lam2 < 0.0) lam2 = 0.0;
    double p = std::sqrt(lam1) / (2.0 * m12), q = std::sqrt(lam2) / (2.0 * m12);
    return (s13 - m3 * m3 - m1 * m1 - 2.0 * E3 * E1) / (-2.0 * p * q);
  }
  inline double thetaprime(double c) { return std::acos(clip1(c)) / 3.14159265358979323846; }
  inline double folded(double t) { return t > 0.5 ? 1.0 - t : t; }
  // {s12, s13, s23} com m(hhh) = mB: p_i -> a_i p_i (direcao fixa), o mesmo de dalitz.constrain_mass
  inline std::array<double, 3> dtf_s(double px1, double py1, double pz1, double px2, double py2, double pz2,
                                     double px3, double py3, double pz3, double m1, double m2, double m3,
                                     double mB, double ra, double rb, int nit) {
    double p[3][3] = {{px1, py1, pz1}, {px2, py2, pz2}, {px3, py3, pz3}};
    double m[3] = {m1, m2, m3}, pp[3], V[3], a[3] = {1.0, 1.0, 1.0}, E[3];
    for (int i = 0; i < 3; ++i) {
      pp[i] = p[i][0] * p[i][0] + p[i][1] * p[i][1] + p[i][2] * p[i][2];
      double s = ra + rb * std::sqrt(pp[i]) / 1000.0;
      V[i] = s * s;
    }
    for (int it = 0; it < nit; ++it) {
      double Et = 0.0, P[3] = {0.0, 0.0, 0.0};
      for (int i = 0; i < 3; ++i) {
        E[i] = std::sqrt(m[i] * m[i] + a[i] * a[i] * pp[i]);
        Et += E[i];
        for (int k = 0; k < 3; ++k) P[k] += a[i] * p[i][k];
      }
      double num = Et * Et - (P[0] * P[0] + P[1] * P[1] + P[2] * P[2]) - mB * mB, den = 0.0, g[3];
      for (int i = 0; i < 3; ++i) {
        g[i] = 2.0 * (Et * a[i] * pp[i] / E[i] - (P[0] * p[i][0] + P[1] * p[i][1] + P[2] * p[i][2]));
        num += g[i] * (1.0 - a[i]);
        den += V[i] * g[i] * g[i];
      }
      double lam = num / den;
      for (int i = 0; i < 3; ++i) a[i] = 1.0 - lam * V[i] * g[i];
    }
    double q[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int k = 0; k < 3; ++k) q[i][k] = a[i] * p[i][k];
      E[i] = std::sqrt(m[i] * m[i] + a[i] * a[i] * pp[i]);
    }
    std::array<double, 3> out;
    int ij[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int n = 0; n < 3; ++n) {
      int i = ij[n][0], j = ij[n][1];
      double e = E[i] + E[j], x = q[i][0] + q[j][0], y = q[i][1] + q[j][1], z = q[i][2] + q[j][2];
      out[n] = e * e - x * x - y * y - z * z;
    }
    return out;
  }
}
"""
_CPP_READY = None
_STAGE_IDS = itertools.count()


def ensure_rdf_helpers():
    """Declara (uma vez por processo) as funcoes C++ ffdz::* usadas nas expressoes do RDataFrame."""
    global _CPP_READY
    if _CPP_READY is None:
        import ROOT
        _CPP_READY = bool(ROOT.gInterpreter.Declare(_CPP_HELPERS))
        if not _CPP_READY:
            print("[AVISO] Nao consegui declarar as funcoes C++ do Dalitz (ffdz::*) -- Dalitz dos niveis nao gravados desligado.")
    return _CPP_READY


def _sample_columns(dcfg, sample, channel):
    """Colunas do Dalitz (MeV) da amostra. Fator de unidade SEMPRE 1. Os modelos de nome do dalitz.yaml aceitam {M},
    {M12}, {M13}, {M23}: as branches NATIVAS da hipotese do canal (KPIPI -> B_M_Kpipi, B_M12_Kpi, B_M13_Kpi,
    B_M23_pipi -- utils_selections/masses.py)."""
    if str(dcfg.get("units", "")).lower() != "mev":
        raise ValueError("configs/dalitz/dalitz.yaml sem 'units: MeV' (formato antigo em GeV)")
    native = {"CH": channel.upper(), **{k.upper(): v for k, v in native_masses.channel_columns(channel).items()}}
    cc = {k: (v.format(**native) if isinstance(v, str) else v) for k, v in dcfg["columns"][sample].items()}
    for key in ("MeV_to_GeV", "bmass_MeV_to_GeV"):
        if float(cc.get(key, 1.0)) != 1.0:
            raise ValueError(f"configs/dalitz/dalitz.yaml: columns.{sample}.{key} != 1 (todas as colunas sao MeV)")
    return cc, 1.0, 1.0


def book_stage_dalitz(node, channel, sample, dcfg):
    """Agenda (lazy) o histograma 2D do Dalitz de um no do RDataFrame."""
    ch = channel.upper()
    full_layout = channel_layout(ch, dcfg)
    sym, fold, (a, b, c), masses = full_layout
    sa, sb, sc = sq_triplet(full_layout)
    if sym and not fold:
        raise NotImplementedError("sym: true com fold: false usa troca ALEATORIA das tracks -- so o pandas faz isso.")
    m = dict(zip((1, 2, 3), masses))
    cc, unit, bunit = _sample_columns(dcfg, sample, ch)
    mb, win = float(dcfg["m_b_mev"]), float(dcfg["mass_window_mev"])
    p = f"ffdz{next(_STAGE_IDS)}_"
    dtf = sample == "data" and data_dtf(dcfg)

    g = node
    if dtf:
        o = _dtf_options(dcfg)
        args = ", ".join(f"(double)({col})" for col in MOMENTA)
        g = g.Define(f"{p}dtf", f"ffdz::dtf_s({args}, {m[1]:.17g}, {m[2]:.17g}, {m[3]:.17g}, {mb:.17g}, "
                                f"{o['res_a']:.17g}, {o['res_b_per_gev']:.17g}, {o['iterations']})")
        for n, (i, j) in enumerate(((1, 2), (1, 3), (2, 3))):
            g = g.Define(f"{p}s{i}{j}", f"{p}dtf[{n}]")
    else:
        for (i, j), col in (((1, 2), cc["m12"]), ((1, 3), cc["m13"]), ((2, 3), cc["m23"])):
            g = g.Define(f"{p}s{i}{j}", f"((double)({col}) / {unit:.17g}) * ((double)({col}) / {unit:.17g})")
    g = g.Define(f"{p}bm", f"(double)({cc['bmass']}) / {bunit:.17g}")
    kin = f"{mb:.17g}" if dtf else f"{p}bm"
    g = g.Filter(f"{p}bm > {mb - win:.17g} && {p}bm < {mb + win:.17g}")
    cuts = [f"{p}s{i}{j} > {(m[i] + m[j]) ** 2:.17g} && {p}s{i}{j} < ({kin} - {m[k]:.17g}) * ({kin} - {m[k]:.17g})"
            for i, j, k in ((1, 2, 3), (1, 3, 2), (2, 3, 1))]
    g = g.Filter(" && ".join(f"({x})" for x in cuts))

    v1, v2 = _s(a, c), _s(b, c)
    sq_fixed, sq_v1 = _s(sa, sb), _s(sa, sc)
    g = g.Define(f"{p}cos", f"ffdz::costheta({p}{sq_fixed}, {p}{sq_v1}, {m[sa]:.17g}, {m[sb]:.17g}, {m[sc]:.17g}, {kin})")
    g = g.Filter(f"{p}cos >= -1.0 && {p}cos <= 1.0")

    kind = plot_type_for(sample)
    layout = (sym, fold, (a, b, c), masses)
    nx, ny = dalitz_bins(dcfg, kind, fold, ch)
    if kind == "dalitz":
        if fold:
            g = g.Define(f"{p}x", f"std::min({p}{v1}, {p}{v2})").Define(f"{p}y", f"std::max({p}{v1}, {p}{v2})")
        else:
            (xi, xj), (yi, yj) = norm_pairs(layout, ch)
            g = g.Define(f"{p}x", f"{p}{_s(xi, xj)}").Define(f"{p}y", f"{p}{_s(yi, yj)}")
        xr, yr = norm_ranges(layout, ch, dcfg)
    else:
        g = g.Define(f"{p}x", f"ffdz::mprime({p}{sq_fixed}, {m[sa]:.17g}, {m[sb]:.17g}, {m[sc]:.17g}, {kin})")
        theta = f"ffdz::thetaprime({p}cos)"
        g = g.Define(f"{p}y", f"ffdz::folded({theta})" if fold else theta)
        xr, yr = square_ranges(layout)
    model = (f"h_stage_dalitz_{p}", "", nx, float(xr[0]), float(xr[1]), ny, float(yr[0]), float(yr[1]))
    return {"hist": g.Histo2D(model, f"{p}x", f"{p}y"), "kind": kind, "bins": [nx, ny],
            "x_range": [float(xr[0]), float(xr[1])], "y_range": [float(yr[0]), float(yr[1])]}


def stage_dalitz_values(booked):
    """Resultado do Histo2D agendado -> dict serializavel: counts[ix][iy] (ix = bin de x)."""
    th = booked["hist"].GetValue()
    nx, ny = th.GetNbinsX(), th.GetNbinsY()
    counts = [[int(round(th.GetBinContent(i, j))) for j in range(1, ny + 1)] for i in range(1, nx + 1)]
    return {"kind": booked["kind"], "bins": [int(nx), int(ny)], "x_range": booked["x_range"],
            "y_range": booked["y_range"], "n_events": int(sum(map(sum, counts))), "counts": counts}


def probe_stage_dalitz(channel, dcfg):
    """Roda o agendamento (dado e MC) num RDataFrame de UMA linha so pra COMPILAR as expressoes agora -- erro de jit
    aparece aqui, nao no meio da selecao inteira."""
    import ROOT
    for sample in ("data", "mc"):
        cc, _, _ = _sample_columns(dcfg, sample, channel)
        node = ROOT.RDataFrame(1)
        for col in dict.fromkeys([cc["m12"], cc["m13"], cc["m23"], cc["bmass"]] + MOMENTA):
            node = node.Define(col, "1.0")
        stage_dalitz_values(book_stage_dalitz(node, channel, sample, dcfg))


def plot_stage_hist(ax, hd, label, layout, channel, dcfg=None):
    """Um painel do Dalitz a partir do histograma da selecao (mesmos rotulos/fontes/cor/escala log do
    plot_2d_distributions)."""
    (_, _, xl_n, yl_n), (_, _, xl_s, yl_s) = dalitz_axes(layout, channel)
    if hd["kind"] == "square":
        xl, yl, tag, fs, k = xl_s, yl_s, " (SDP)", 40, 1.0
    else:
        xl, yl, tag, fs, k = xl_n, yl_n, " (Dalitz)", 45, NORM_SCALE
    h = np.asarray(hd["counts"], dtype=float)
    filled = h > 0
    if not filled.any():
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"{label}\n(no data)", transform=ax.transAxes, ha="center", va="center", fontsize=40)
        return
    xe = np.linspace(hd["x_range"][0], hd["x_range"][1], h.shape[0] + 1) * k
    ye = np.linspace(hd["y_range"][0], hd["y_range"][1], h.shape[1] + 1) * k
    mesh = ax.pcolormesh(xe, ye, np.ma.masked_less_equal(h, 0).T, cmap="viridis", norm=LogNorm())
    cbar = plt.colorbar(mesh, ax=ax)
    cbar.ax.tick_params(labelsize=40)
    ax.set_title(label + tag, fontsize=40)
    ax.set_xlabel(xl, fontsize=fs)
    ax.set_ylabel(yl, fontsize=fs)
    style_axes(ax, hd["kind"], layout, channel, dcfg or load_config(), fs)


def plot_dalitz_levels(channel, entries, out_paths, dcfg, all_path=None):
    """DALITZ_LEVELS_<CH>_<k>.pdf (final_mass)."""
    layout = channel_layout(channel, dcfg)
    bins_sq, bins_norm = dalitz_bins(dcfg, "square", layout[1], channel), dalitz_bins(dcfg, "dalitz", layout[1], channel)
    samples = (("data", "Data"), ("mc", "MC"))

    panels = []
    for label, paths in entries:
        row = {}
        for sample, _ in samples:
            spec, path = None, paths.get(sample)
            if _sample_files(path):
                print(f"Processando {label} ({sample})...")
                df = read_sample(path, channel, sample, dcfg, dtf=(sample == "data"))
                if df is not None and not df.empty:
                    spec = ("df", df)
            stage = (paths.get("stage") or {}).get(sample)
            if spec is None and stage:
                print(f"Processando {label} ({sample}): nivel nao gravado -- histograma da selecao acumulada.")
                spec = ("hist", stage)
            if spec is None:
                print(f"[AVISO] Dalitz ({channel}/{label}/{sample}): sem arquivo ({path}) nem histograma da "
                      f"selecao -- painel vazio.")
            row[sample] = spec
        panels.append(row)

    def draw(idx, out_path):
        n = max(len(idx), 1)
        with reference_style():
            fig, axes = plt.subplots(2, n, figsize=(16 * n, 14 * 2), squeeze=False)
            for col, i in enumerate(idx):
                label = entries[i][0]
                for row, (sample, tag) in enumerate(samples):
                    ax, spec = axes[row, col], panels[i][sample]
                    if spec is None:
                        ax.set_axis_off()
                        ax.text(0.5, 0.5, f"{label} - {tag}\n(no data)", transform=ax.transAxes,
                                ha="center", va="center", fontsize=40)
                    elif spec[0] == "hist":
                        plot_stage_hist(ax, spec[1], f"{label} - {tag}", layout, channel, dcfg)
                    else:
                        pt = plot_type_for(sample)
                        plot_2d_distributions(ax if pt == "square" else None, ax if pt == "dalitz" else None,
                                              spec[1], f"{label} - {tag}", bins_sq, bins_norm, sample, pt, layout,
                                              channel, dcfg)
            fig.tight_layout()
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            fig.savefig(out_path)
            plt.close(fig)
        print(f"[SUCCESS] PDF (Dalitz por nivel, {channel.upper()}: {', '.join(entries[i][0] for i in idx)}) "
              f"salvo em: {out_path}")

    for idx, out_path in zip(np.array_split(np.arange(len(entries)), len(out_paths)), out_paths):
        draw(list(idx), out_path)
    outputs = list(out_paths)
    if all_path:
        draw(list(range(len(entries))), all_path)
        outputs.append(all_path)
    return outputs


def plot_mva_dalitz(channel, files, branch, cut, out_dir, dcfg):
    """Threshold do MVA: pra dado (Dalitz) e MC (SDP), o Dalitz DEPOIS do melhor corte (DALITZ_<CH>_<sample>.pdf) e
    a diferenca depois do veto - depois do corte (DALITZ_DIFF_<CH>_<sample>.pdf)."""
    ch = channel.upper()
    layout = channel_layout(ch, dcfg)
    bins_sq, bins_norm = dalitz_bins(dcfg, "square", layout[1], channel), dalitz_bins(dcfg, "dalitz", layout[1], channel)
    os.makedirs(out_dir, exist_ok=True)
    outputs = []
    for sample, tag in (("data", "Data"), ("mc", "MC")):
        df = read_sample(files.get(sample), ch, sample, dcfg, extra_cols=[branch])
        if df is None or df.empty or branch not in df.columns:
            print(f"[AVISO] Dalitz do MVA ({ch}/{sample}): sem dado -- pulado.")
            continue
        sel = df[df[branch] > cut]
        pt = plot_type_for(sample)
        with reference_style():
            fig, ax = plt.subplots(1, 1, figsize=(16, 14))
            plot_2d_distributions(ax if pt == "square" else None, ax if pt == "dalitz" else None,
                                  sel, f"{tag}, MVA cut > {cut:g}", bins_sq, bins_norm, sample, pt, layout, ch, dcfg)
            fig.tight_layout()
            outputs.append(os.path.join(out_dir, f"DALITZ_{ch}_{sample}.pdf"))
            fig.savefig(outputs[-1])
            plt.close(fig)

            fig, ax = plt.subplots(1, 1, figsize=(16, 14))
            plot_2d_difference(ax, df, sel, f"{tag}, Veto - MVA cut", bins_sq if pt == "square" else bins_norm,
                               pt, layout, ch, dcfg)
            fig.tight_layout()
            outputs.append(os.path.join(out_dir, f"DALITZ_DIFF_{ch}_{sample}.pdf"))
            fig.savefig(outputs[-1])
            plt.close(fig)
        print(f"  -> DALITZ_{ch}_{sample}.pdf e DALITZ_DIFF_{ch}_{sample}.pdf ({len(df)} -> {len(sel)} eventos)")
    return outputs


# ------------------------------------------------------------------------------------------ Dalitz dos momentos

MOMENTA = [f"p{i}_P{a}" for i in (1, 2, 3) for a in "XYZ"]


def momentum_variables(cols, channel, dcfg, dtf=False):
    """Variaveis do Dalitz a partir dos momentos dos tracos (sem DTF), com a massa do proprio candidato e o par do
    dalitz.yaml: DP_S12/DP_S13/DP_S23 (GeV^2), DP_SLOW/DP_SHIGH (par do SDP com o terceiro traco), SQDP_M e SQDP_TH
    (theta' dobrado nos canais com fold). dtf=True (com data_mass_constraint ligado no dalitz.yaml): momentos com
    m(hhh) = m_B (constrain_mass)."""
    layout = channel_layout(channel, dcfg)
    _, fold, (a, b, c), masses = layout
    sa, sb, sc = sq_triplet(layout)
    m = dict(zip((1, 2, 3), masses))
    p = {i: np.column_stack([np.asarray(cols[f"p{i}_P{x}"], float) for x in "XYZ"]) for i in (1, 2, 3)}
    if dtf and data_dtf(dcfg):
        p = constrain_mass(p, masses, float(dcfg["m_b_mev"]), dcfg)
    E = {i: np.sqrt((p[i] ** 2).sum(1) + m[i] ** 2) for i in (1, 2, 3)}
    s = {(i, j): (E[i] + E[j]) ** 2 - ((p[i] + p[j]) ** 2).sum(1) for i, j in ((1, 2), (1, 3), (2, 3))}

    def S(i, j):
        return s[tuple(sorted((i, j)))]
    mb = np.sqrt(np.clip(sum(s.values()) - sum(v ** 2 for v in masses), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        mp, tp, _, _ = calculate_kinematics(S(sa, sb), S(sa, sc), mb, m[sa], m[sb], m[sc])
    tp = np.nan_to_num(tp, nan=0.5)
    return {"DP_S12": S(1, 2) * NORM_SCALE, "DP_S13": S(1, 3) * NORM_SCALE, "DP_S23": S(2, 3) * NORM_SCALE,
            "DP_SLOW": np.minimum(S(a, c), S(b, c)) * NORM_SCALE, "DP_SHIGH": np.maximum(S(a, c), S(b, c)) * NORM_SCALE,
            "SQDP_M": mp, "SQDP_TH": np.minimum(tp, 1 - tp) if fold else tp}


def momentum_axes(channel, dcfg):
    """{"dalitz": (x, y), "square": (x, y)} (nomes de momentum_variables), {nome: rotulo}, {nome: intervalo}."""
    layout = channel_layout(channel, dcfg)
    (_, _, xl_n, yl_n), (_, _, xl_s, yl_s) = dalitz_axes(layout, channel)
    if layout[1]:
        nx, ny = "DP_SLOW", "DP_SHIGH"
    else:
        (xi, xj), (yi, yj) = norm_pairs(layout, channel)
        nx, ny = f"DP_S{xi}{xj}", f"DP_S{yi}{yj}"
    rn = [tuple(v * NORM_SCALE for v in r) for r in norm_ranges(layout, channel, dcfg)]
    rs = list(square_ranges(layout))
    labels = {f"DP_S{i}{j}": rf"$m^2({_pair_tex(channel, i, j)})$" + _NORM_UNIT for i, j in ((1, 2), (1, 3), (2, 3))}
    labels.update({nx: xl_n, ny: yl_n, "SQDP_M": xl_s, "SQDP_TH": yl_s})
    ranges = {nx: rn[0], ny: rn[1], "SQDP_M": rs[0], "SQDP_TH": rs[1]}
    return {"dalitz": (nx, ny), "square": ("SQDP_M", "SQDP_TH")}, labels, ranges


@contextmanager
def style_or_plain():
    """reference_style() se o mplhep estiver instalado; senao o estilo padrao."""
    try:
        import mplhep  # noqa: F401
    except ImportError:
        yield
        return
    with reference_style():
        yield


def _eff_bin(X, w, passa, edges, n_min=30):
    """N_depois / N_antes do corte por bin (a eficiencia do bin, entre 0 e 1) e o erro binomial; bins com
    N_eff < n_min mascarados. Com w = 1, conta candidatos."""
    def h(sel, ww):
        return np.histogramdd(X[sel], edges, weights=ww)[0]
    tot, w2t = h(slice(None), w), h(slice(None), w ** 2)
    pas, w2p = h(passa, w[passa]), h(passa, w[passa] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        eff = pas / tot
        neff = tot ** 2 / w2t
        err = np.sqrt(np.clip(w2p * (1 - eff) ** 2 + (w2t - w2p) * eff ** 2, 0, None)) / tot
        err = np.maximum(err, 1.0 / neff)
    bad = ~(neff >= n_min) | ~(tot > 0) | ~np.isfinite(eff)
    return np.ma.masked_where(bad, eff), np.ma.masked_where(bad, err)


def _chi2_flat(r, er, ref=1.0):
    return float((((r - ref) / er) ** 2).sum() / max(r.count(), 1))


def _chi2_dm(a, b):
    (ra, ea), (rb, eb) = a, b
    q = (ra - rb) ** 2 / (ea ** 2 + eb ** 2)
    return float(q.sum() / max(q.count(), 1))



def _plot_cut_hist(path, channel, samples, names, labels, ranges, cut_label, eps, nbins, window_mev):
    """As 4 variaveis do Dalitz em 1D, antes e depois do corte, com a razao depois/antes embaixo: uma pagina para o
    dado e outra para o MC (candidatos sem peso, na janela de massa)."""
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with PdfPages(path) as pdf:
        for k in ("data", "mc"):
            tag, cols, w, passa = samples[k]
            fig, axs = plt.subplots(2, len(names), figsize=(12 * len(names), 22), sharex="col",
                                    gridspec_kw={"height_ratios": [3, 1.4]})
            for j, c in enumerate(names):
                x = np.asarray(cols[c], float)
                e = np.linspace(*ranges[c], int(nbins) + 1)
                cen = 0.5 * (e[1:] + e[:-1])
                h0, _ = np.histogram(x, e, weights=w)
                h1, _ = np.histogram(x[passa], e, weights=w[passa])
                ax = axs[0, j]
                ax.stairs(h0, e, color="#0b1d51", lw=4, label="no MVA cut")
                ax.stairs(h1, e, color="#e34948", lw=4, label=cut_label)
                ax.set_ylim(0, 1.35 * max(float(h0.max()), 1.0))
                ax.set_xlim(e[0], e[-1])
                ax.set_ylabel("candidates", fontsize=42)
                ax.tick_params(axis="both", which="major", labelsize=34)
                ax.legend(fontsize=32, loc="upper right",
                          title=rf"{tag}, $|m - m_B| < {window_mev:g}$ MeV$/c^2$" if j == 0 else None,
                          title_fontsize=32)
                r, er = _eff_bin(x[:, None], w, passa, [e])
                ok = ~np.ma.getmaskarray(r)
                ax = axs[1, j]
                ax.errorbar(cen[ok], r.data[ok], er.data[ok], fmt="o", color="k", ms=11, lw=3, capsize=0)
                ax.axhline(eps[k], color="black", ls="--", lw=3)
                vals = list(r.data[ok] - er.data[ok]) + list(r.data[ok] + er.data[ok]) + [eps[k]]
                lo, hi = min(vals), max(vals)
                span = max(hi - lo, 0.01)
                ax.set_ylim(lo - 0.15 * span, hi + 0.15 * span)
                ax.set_xlabel(labels[c], fontsize=42)
                ax.set_ylabel("after / before", fontsize=38)
                ax.tick_params(axis="both", which="major", labelsize=34)
            fig.tight_layout()
            grid_header(fig, channel, data=k == "data")
            pdf.savefig(fig)
            plt.close(fig)
    return path


def plot_cut_ratio(channel, dcfg, samples, cut_label, out_2d, out_1d, ratio_bins=(25, 24), bins_1d=20, z=None,
                   out_hist=None):
    """Dalitz antes e depois do corte e a eficiencia do corte por bin relativa a total, eps_bin / eps_total (branco = 1:
    o corte nao esculpe o Dalitz; escala simetrica 1 +- z, z do percentil 95 dos desvios do dado e do MC juntos). samples = {"data": (rotulo, cols,
    pesos, passa), "mc": (...)}, cols com as colunas de momentum_variables (pesos 1 = candidatos sem peso). O dado vai
    no Dalitz normal e o MC no SDP (o layout dos Dalitz do pipeline). out_1d: a razao em 1D, dado e MC, nas 4
    variaveis; out_hist: as 4 variaveis antes e depois do corte, com a razao embaixo. Os chi2/ndf (contra a
    eficiencia total) vao so para as linhas da tabela, nao nos plots."""
    layout = channel_layout(channel, dcfg)
    axes_of, labels, ranges = momentum_axes(channel, dcfg)
    kind_of = {"data": "dalitz", "mc": "square"}
    bins_d = {"dalitz": dalitz_bins(dcfg, "dalitz", layout[1], channel), "square": dalitz_bins(dcfg, "square", layout[1], channel)}
    eps = {k: float(w[p].sum() / w.sum()) for k, (_, _, w, p) in samples.items()}
    rows, maps = [], {}
    for k, (tag, cols, w, passa) in samples.items():
        kind = kind_of[k]
        nx, ny = axes_of[kind]
        nb = int(ratio_bins[0 if kind == "dalitz" else 1])
        nby = nb // 2 if (layout[1] and kind == "square") else nb
        edges = [np.linspace(*ranges[nx], nb + 1), np.linspace(*ranges[ny], nby + 1)]
        X = np.column_stack([np.asarray(cols[nx], float), np.asarray(cols[ny], float)])
        maps[k] = (X, edges) + _eff_bin(X, w, passa, edges)
    devs = np.concatenate([np.abs(v[2].compressed() / eps[k] - 1) for k, v in maps.items()])
    if not z:
        v = max(float(np.percentile(devs, 95)) if devs.size else 0.0, 1e-3)
        p10 = 10 ** np.floor(np.log10(v))
        z = float(np.ceil(v / p10) * p10)
    outputs = []
    with style_or_plain():
        fig, axes = plt.subplots(2, 3, figsize=(16 * 3, 14 * 2))
        for row, (k, (tag, cols, w, passa)) in enumerate(samples.items()):
            kind = kind_of[k]
            nx, ny = axes_of[kind]
            X, edges, r, er = maps[k]
            tail, fs = (" (Dalitz)", 45) if kind == "dalitz" else (" (SDP)", 40)
            rng = [ranges[nx], ranges[ny]]
            for col, (sel, title) in enumerate(((slice(None), f"{tag}, no MVA cut"), (passa, f"{tag}, {cut_label}"))):
                ax = axes[row, col]
                hh, xe, ye = np.histogram2d(X[sel, 0], X[sel, 1], bins=list(bins_d[kind]), range=rng, weights=w[sel])
                mesh = ax.pcolormesh(xe, ye, np.ma.masked_less_equal(hh, 0).T, cmap="viridis", norm=LogNorm())
                plt.colorbar(mesh, ax=ax).ax.tick_params(labelsize=40)
                ax.set_title(title + tail, fontsize=40, loc="right")
            ax = axes[row, 2]
            mesh = ax.pcolormesh(edges[0], edges[1], (r / eps[k]).T, cmap="RdBu_r", vmin=1 - z, vmax=1 + z)
            cb = plt.colorbar(mesh, ax=ax)
            cb.ax.tick_params(labelsize=40)
            cb.set_label(r"$\varepsilon_{\rm bin}\,/\,\varepsilon_{\rm total}$", fontsize=40)
            ax.set_title(f"{tag}, cut / no cut{tail}\n" + rf"$\chi^2$/ndf vs 1 = {_chi2_flat(r, er, eps[k]):.2f},  "
                         rf"$\varepsilon_{{\rm total}}$ = {eps[k]:.4f}", fontsize=40, loc="right")
            header(axes[row, 0], None, data=k == "data")
            for ax in axes[row]:
                ax.set_xlabel(labels[nx], fontsize=fs)
                ax.set_ylabel(labels[ny], fontsize=fs)
                style_axes(ax, kind, layout, channel, dcfg, 40)
            rows.append({"map": "Dalitz" if kind == "dalitz" else "SDP", "sample": k, "eps_total": eps[k],
                         "bins": int(r.count()), "chi2_ndf_vs_eps_total": _chi2_flat(r, er, eps[k])})
        fig.tight_layout()
        os.makedirs(os.path.dirname(out_2d) or ".", exist_ok=True)
        fig.savefig(out_2d)
        plt.close(fig)
        outputs.append(out_2d)

        names = list(axes_of["dalitz"]) + list(axes_of["square"])
        fig, axes = plt.subplots(2, 2, figsize=(32, 28))
        for ax, c in zip(axes.flat, names):
            e = np.linspace(*ranges[c], int(bins_1d) + 1)
            cen = 0.5 * (e[1:] + e[:-1])
            res1, vals = {}, []
            for k, color, mk in (("data", "k", "o"), ("mc", "#0b1d51", "s")):
                tag, cols, w, passa = samples[k]
                r, er = _eff_bin(np.asarray(cols[c], float)[:, None], w, passa, [e])
                res1[k] = (r, er)
                ok = ~np.ma.getmaskarray(r)
                ax.errorbar(cen[ok], r.data[ok], er.data[ok], fmt=mk, color=color, ms=14, lw=3, capsize=0, label=tag)
                ax.axhline(eps[k], color=color, ls="--", lw=3, alpha=0.7)
                vals += list(r.data[ok] - er.data[ok]) + list(r.data[ok] + er.data[ok]) + [eps[k]]
            lo_y, hi_y = min(vals), max(vals)
            span = max(hi_y - lo_y, 0.01)
            ax.set_ylim(lo_y - 0.1 * span, hi_y + 0.6 * span)
            ax.set_xlim(e[0], e[-1])
            ax.set_xlabel(labels[c], fontsize=45)
            ax.set_ylabel(r"$N_{\rm after}\,/\,N_{\rm before}$", fontsize=45)
            ax.tick_params(axis="both", which="major", labelsize=36)
            ax.legend(fontsize=32, loc="upper center", ncol=2)
            rows.append({"map": f"1D {c}", "sample": "data / mc / data vs mc", "eps_total": None, "bins": int(bins_1d),
                         "chi2_ndf_vs_eps_total": [_chi2_flat(*res1["data"], eps["data"]),
                                                   _chi2_flat(*res1["mc"], eps["mc"]),
                                                   _chi2_dm(res1["data"], res1["mc"])]})
        fig.tight_layout()
        grid_header(fig, channel)
        fig.savefig(out_1d)
        plt.close(fig)
        outputs.append(out_1d)

        if out_hist:
            outputs.append(_plot_cut_hist(out_hist, channel, samples, names, labels, ranges, cut_label, eps,
                                          2 * int(bins_1d), float(dcfg["mass_window_mev"])))
    for p in outputs:
        print(f"  -> {p}")
    return rows
