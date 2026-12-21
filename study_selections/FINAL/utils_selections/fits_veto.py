"""Fit generico de uma ressonancia (ex: D0 -> h h) em N pares de variaveis de massa (reflexoes/hipoteses de miss-
ID), com sinal = 2 Gaussianas (mesma media."""

import os
import traceback
import numpy as np
import matplotlib.pyplot as plt
import yaml
import tensorflow as tf
import zfit

from .common import get_tree_name
from .plotting import apply_lhcb_style, apply_fit_axes_style, fit_text_box, grid_header, FIT_COLOR
from .plot_d0_veto import _mass_label_latex, _curves_max, raise_ceiling_under
from .veto_uniform import are_mirrors, parse, vclass


class ShiftingExponential(zfit.pdf.ZPDF):
    _PARAMS = ["lambda_", "shift"]

    def _unnormalized_pdf(self, x):
        data = x.unstack_x()
        return tf.exp(self.params["lambda_"] * (data - self.params["shift"]))


def bin_edges(data, mass_range, n_bins):
    """Bins do histograma. As massas nativas vem discretizadas na tupla (poucos valores possiveis, com passo que nem
    sempre e constante): bin de largura fixa pega ora k, ora k+1 desses valores e o histograma fica serrilhado. Com
    valores discretos, cada bin junta exatamente k valores vizinhos e as bordas caem no meio entre dois deles."""
    lo, hi = (float(v) for v in mass_range)
    d = np.asarray(data, dtype=np.float64)
    d = d[(d >= lo) & (d <= hi)]
    x = np.unique(d)
    if 10 < len(x) < 0.2 * len(d):
        k = max(1, int(round((hi - lo) / n_bins / float(np.median(np.diff(x))))))
        mids = 0.5 * (x[1:] + x[:-1])
        edges = np.concatenate([[max(lo, x[0] - 0.5 * (x[1] - x[0]))], mids[k - 1::k]])
        if len(edges) > 5:
            return edges
    return np.linspace(lo, hi, n_bins + 1)


def compute_chi2_ndf(data, model, edges, n_free_params):
    """chi2 de Pearson (variancia = valor do MODELO no bin)."""
    counts = np.histogram(data, bins=edges)[0]
    w = np.diff(edges)
    n_bins = len(counts)
    sub = (edges[:-1, None] + (np.arange(9) + 0.5)[None, :] / 9 * w[:, None]).ravel()
    yield_total = float(model.get_yield().value())
    model_vals = model.pdf(sub).numpy().reshape(n_bins, 9).mean(axis=1) * yield_total * w
    var = np.where(model_vals > 0, model_vals, 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2_val = np.sum((counts - model_vals) ** 2 / var)
    ndf = n_bins - n_free_params
    return chi2_val, ndf, (chi2_val / ndf if ndf > 0 else 0)

D0_FIT_FONTSIZE = {"title": 60, "label": 54, "tick": 50, "legend": 46, "text": 46}
D0_FIT_PANEL = (22, 16)
_D0_FIT_LEGEND_KW = dict(fontsize=D0_FIT_FONTSIZE["legend"], frameon=True, handlelength=1.2,
                         handletextpad=0.4, borderaxespad=0.4)


def _legend_below_text(fig, panels):
    """Caixa de texto (canto esquerdo) e legenda (direito) na mesma altura se encostam quando o texto e largo (ex."""
    fig.canvas.draw()
    for ax, boxes, curves in panels:
        text_box, leg = boxes
        to_axes = ax.transAxes.inverted()
        t = text_box.get_bbox_patch().get_window_extent().transformed(to_axes)
        l = leg.get_window_extent().transformed(to_axes)
        if t.x1 + 0.02 < l.x0:
            continue
        x0, x1 = ax.get_xlim()
        span = (l.x1 - l.x0 + 0.02) * (x1 - x0)
        left = _curves_max(curves, x0, x0 + span) or 0.0
        right = _curves_max(curves, x1 - span, x1) or 0.0
        anchor_x, loc = (0.0, "upper left") if left < right else (1.0, "upper right")
        boxes[1] = ax.legend(loc=loc, bbox_to_anchor=(anchor_x, t.y0 - 0.02), bbox_transform=ax.transAxes,
                             **_D0_FIT_LEGEND_KW)

_SIGNAL_MODEL_DEFAULTS = {
    "double_gauss": {
        "sigma_narrow": [3.0, 0.1, 20.0],
        "sigma_wide": [7.0, 0.5, 50.0],
        "frac_gauss": [0.5, 0.0, 1.0],
    },
    "gauss": {
        "sigma": [8.0, 3.0, 20.0],
    },
    "gauss_double_cb": {
        "sigma_gauss": [10.0, 1.0, 40.0],
        "sigma_cb": [6.0, 1.0, 30.0],
        "alpha_l": [1.5, 0.2, 8.0], "n_l": [3.0, 0.5, 100.0],
        "alpha_r": [1.5, 0.2, 8.0], "n_r": [3.0, 0.5, 100.0],
        "frac_gauss": [0.3, 0.0, 1.0],
    },
}


def _build_signal_pdf(signal_model, obs, mu, tag, var_overrides, sigma_scale=1.0):
    """(sig_pdf, {chave: zfit.Parameter}) do modelo de sinal escolhido."""
    params = {}
    for key, default in _SIGNAL_MODEL_DEFAULTS[signal_model].items():
        init, lo, hi = var_overrides.get(key, default)
        if key.startswith("sigma"):
            init = float(np.clip(init * sigma_scale, lo, hi))
        params[key] = zfit.Parameter(f"{key}_{tag}", init, lo, hi)
    if signal_model == "gauss":
        return zfit.pdf.Gauss(mu=mu, sigma=params["sigma"], obs=obs), params
    if signal_model == "double_gauss":
        g1 = zfit.pdf.Gauss(mu=mu, sigma=params["sigma_narrow"], obs=obs)
        g2 = zfit.pdf.Gauss(mu=mu, sigma=params["sigma_wide"], obs=obs)
        return zfit.pdf.SumPDF([g1, g2], fracs=[params["frac_gauss"]]), params
    gauss = zfit.pdf.Gauss(mu=mu, sigma=params["sigma_gauss"], obs=obs)
    dcb = zfit.pdf.DoubleCB(mu=mu, sigma=params["sigma_cb"], alphal=params["alpha_l"], nl=params["n_l"],
                            alphar=params["alpha_r"], nr=params["n_r"], obs=obs)
    return zfit.pdf.SumPDF([gauss, dcb], fracs=[params["frac_gauss"]]), params


def _sigma_eff(signal_model, shape):
    """Largura efetiva = soma em quadratura das 2 larguras de nucleo, pesada pela fracao -- mesma formula nos 2
    modelos (caudas da DCB de fora, como de costume)."""
    if signal_model == "gauss":
        return float(shape["sigma"])
    if signal_model == "double_gauss":
        s_a, s_b = shape["sigma_narrow"], shape["sigma_wide"]
    else:
        s_a, s_b = shape["sigma_gauss"], shape["sigma_cb"]
    f = shape["frac_gauss"]
    return float(np.sqrt(f * s_a ** 2 + (1 - f) * s_b ** 2))


def _check_mev(name, arr):
    """Confere que a massa de dois corpos esta em MeV/c^2 (mediana > 100); nada e convertido."""
    import numpy as _np
    arr = _np.asarray(arr, dtype=_np.float64)
    if arr.size and not _np.nanmedian(_np.abs(arr)) > 100.0:
        raise ValueError(f"veto: coluna {name} com mediana {_np.nanmedian(arr):.4g} -- esperado MeV/c^2")
    return arr


_RETRY_SIGMA_SCALE = (1.0, 1.0, 0.7, 1.4)


def _retry_start(data, mass_range, mass_guess, n_try):
    """Chutes iniciais da tentativa n_try. Tentativa 0."""
    lo, hi = mass_range
    n = len(data)
    if n_try == 0:
        return {"mu_limits": (lo, hi), "sigma_scale": 1.0, "lambda": None,
                "n_sig": n * 0.7, "n_bkg": n * 0.3}
    width = hi - lo
    side = 0.25 * width
    d_left = max(int(np.sum(data < lo + side)), 1) / side
    d_right = max(int(np.sum(data > hi - side)), 1) / side
    n_bkg = min(0.98 * n, 0.5 * (d_left + d_right) * width)
    n_sig = max(n - n_bkg, 0.02 * n)
    return {
        "mu_limits": (max(lo, mass_guess - side), min(hi, mass_guess + side)),
        "sigma_scale": _RETRY_SIGMA_SCALE[min(n_try, len(_RETRY_SIGMA_SCALE) - 1)],
        "lambda": float(np.log(d_right / d_left) / (width - side)),
        "n_sig": n_sig, "n_bkg": n - n_sig,
    }


def _fit_state(result, params):
    """Resumo de 1 linha de um fit que nao convergiu, pro log."""
    parts = [f"valid={result.valid}"]
    try:
        parts.append(f"edm={float(result.edm):.3g}")
    except Exception:
        pass
    for name, p in params.items():
        v = float(p.value())
        flag = ""
        try:
            lo, hi = float(p.lower), float(p.upper)
            if min(v - lo, hi - v) <= 1e-3 * (hi - lo):
                flag = " (no limite)"
        except Exception:
            pass
        parts.append(f"{name}={v:.4g}{flag}")
    return ", ".join(parts)


def _params_at_limit(params, rel=1e-3):
    """Nomes dos parametros (zfit) encostados no limite inferior/superior."""
    out = []
    for name, p in params.items():
        try:
            v, lo, hi = float(p.value()), float(p.lower), float(p.upper)
        except Exception:
            continue
        if min(v - lo, hi - v) <= rel * (hi - lo):
            out.append(name)
    return out


def _combined_label(v1, v2, channel):
    """m_{13,23}(K,K): rotulo do fit de m13 e m23 juntos."""
    i1, i2 = ("".join(map(str, parse(v, channel)["pair"])) for v in (v1, v2))
    return _mass_label_latex(v1, channel).replace(f"m_{{{i1}}}", f"m_{{{i1},\\,{i2}}}", 1)


def write_veto_fit_outputs(panels, fit_params, channel, save_path, resonance_name="D0"):
    """<resonance>_Vetos_<CH>.pdf (um painel por fit, de TODOS os veto_studies do canal) + fit_results_<CH>.yaml
    (mu/sigma_eff de todos os fits)."""
    channel_upper = channel.upper()
    os.makedirs(save_path, exist_ok=True)
    apply_lhcb_style()
    n = len(panels)
    n_cols = min(3, int(np.ceil(np.sqrt(n))))
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(D0_FIT_PANEL[0] * n_cols, D0_FIT_PANEL[1] * n_rows),
                             squeeze=False)
    axes_flat = axes.flatten()
    boxes = []
    for ax, info in zip(axes_flat, panels):
        mass_range, mu_decimals = info["mass_range"], info["mu_decimals"]
        bins = info["edges"]
        widths = np.diff(bins)
        bin_width = float(np.mean(widths))
        raw = np.histogram(info["data"], bins=bins)[0]
        counts, err = raw * bin_width / widths, np.sqrt(raw) * bin_width / widths
        centers = (bins[:-1] + bins[1:]) / 2
        ax.errorbar(centers, counts, yerr=err, fmt=".",
                    color=FIT_COLOR["data"], markersize=9, elinewidth=2, label="Data")
        x = np.linspace(*mass_range, 400)
        y = info["model"].pdf(x, norm_range=info["obs"]).numpy() * (info["nsig"] + info["nbkg"]) * bin_width
        ax.plot(x, y, color=FIT_COLOR["total"], lw=4, label="Fit")
        ax.axvspan(info["mu"] - 3 * info["w_eff"], info["mu"] + 3 * info["w_eff"],
                   color=FIT_COLOR["window"], alpha=0.15, label=r"$\mu \pm 3\sigma_{eff}$")
        txt = (fr"$\chi^2$/ndf = {info['chi2_ndf']:.2f}" + "\n"
               + fr"$\mu$ = {info['mu']:.{mu_decimals}f} $\pm$ {info['mu_err']:.{mu_decimals}f} MeV" + "\n"
               + fr"$\sigma_{{eff}}$ = {info['w_eff']:.2f} MeV")
        fit_text_box(ax, txt, fontsize=D0_FIT_FONTSIZE)
        text_box = ax.texts[-1]
        apply_fit_axes_style(ax, xlabel=info["title"] + r" [MeV/$c^2$]", legend_loc=None, fontsize=D0_FIT_FONTSIZE)
        leg = ax.legend(loc="upper right", **_D0_FIT_LEGEND_KW)
        ax.locator_params(axis="both", nbins=5)
        ax.set_xlim(mass_range)
        boxes.append((ax, [text_box, leg], [(centers, counts + err), (x, y)]))
    for j in range(n, len(axes_flat)):
        fig.delaxes(axes_flat[j])
    plt.tight_layout()
    grid_header(fig, channel_upper, fontsize=D0_FIT_FONTSIZE["legend"])
    _legend_below_text(fig, boxes)
    raise_ceiling_under(fig, boxes)
    pdf_output = os.path.join(save_path, f"{resonance_name}_Vetos_{channel_upper}.pdf")
    plt.savefig(pdf_output, dpi=300)
    plt.close(fig)
    print(f"\n--> SUCESSO! Grafico do painel ({n} fits) salvo em: {pdf_output}")
    yaml_output = os.path.join(save_path, f"fit_results_{channel_upper}.yaml")
    with open(yaml_output, "w") as f:
        yaml.dump(fit_params, f, default_flow_style=False)
    print(f"--> Parametros (incluindo largura efetiva) exportados em: {yaml_output}")
    return pdf_output


def run_resonance_veto_fits(
    path_pattern, channel, output_dir, variable_pairs, mass_range,
    mass_guess=1.86484, symmetrize=True,
    tree_name="DecayTree", resonance_name="D0", n_bins=60, n_retries=4,
    chi2_max=None, fit_ranges_by_var=None, signal_model="double_gauss", signal_model_by_var=None,
    mu_decimals=4,
    collect_panels=None,
    mass_range_by_var=None,
):
    """variable_pairs: lista de tuplas/listas. Cada entrada e (var1, var2) (fita as duas -- padrao) ou (var1, var2,
    "skip_v1"/"skip_v2") pra escolher NAO fitar um dos dois lados do par.

    symmetrize: o par do D0 VERDADEIRO que e espelho p1 <-> p2 (m13 e m23 do KKK/PIPIPI) vira UM fit so, com as massas
    m13 e m23 juntas (chave <var1>_SYM); todo o resto (misID, pares que nao sao espelho) e fitado sozinho."""
    import glob
    import ROOT

    channel_upper = channel.upper()
    signal_model_by_var = signal_model_by_var or {}
    for model_name in (signal_model, *signal_model_by_var.values()):
        if model_name not in _SIGNAL_MODEL_DEFAULTS:
            raise ValueError(f"signal_model desconhecido: {model_name!r} "
                             f"(opcoes: {', '.join(_SIGNAL_MODEL_DEFAULTS)})")
    save_path = output_dir
    os.makedirs(save_path, exist_ok=True)

    pairs_norm = []
    skip_keys = set()
    for p in variable_pairs:
        if len(p) == 2:
            v1, v2, skip = p[0], p[1], None
        elif len(p) == 3:
            v1, v2, skip = p
            if skip not in ("skip_v1", "skip_v2"):
                raise ValueError(
                    f"variable_pairs: terceiro elemento invalido {skip!r} em ({v1}, {v2}) "
                    f"-- use 'skip_v1' ou 'skip_v2'."
                )
        else:
            raise ValueError(f"variable_pairs: entrada invalida {p!r} (esperado [v1,v2] ou [v1,v2,'skip_v1'/'skip_v2']).")
        pairs_norm.append((v1, v2, skip))
        suffix = "_SYM" if symmetrize else ""
        if skip == "skip_v1":
            skip_keys.add(f"{v1}{suffix}")
        elif skip == "skip_v2":
            skip_keys.add(f"{v2}{suffix}")

    arquivos = glob.glob(path_pattern)
    if not arquivos:
        print(f">>> [ERRO]: Nenhum arquivo encontrado para o padrao: {path_pattern}")
        return {}

    print("\n" + "=" * 80 + f"\n>>> INICIALIZANDO PROCESSAMENTO EM MeV PARA: {channel_upper}\n" + "=" * 80)
    tree_name = tree_name or get_tree_name(arquivos[0])
    rdf = ROOT.RDataFrame(tree_name, arquivos)
    colunas_disponiveis = [str(col) for col in rdf.GetColumnNames()]

    raw_numpy_dict = {}
    for v1, v2, _skip in pairs_norm:
        if v1 in colunas_disponiveis and v2 in colunas_disponiveis:
            try:
                arrs = rdf.AsNumpy(list(dict.fromkeys([v1, v2])))
                raw_numpy_dict[v1] = _check_mev(v1, arrs[v1].copy())
                raw_numpy_dict[v2] = _check_mev(v2, arrs[v2].copy())
            except Exception as e:
                print(f">>> [ERRO ao ler colunas {v1}/{v2}]: {e}")
        else:
            falta = [v for v in (v1, v2) if v not in colunas_disponiveis]
            raise KeyError(f"[{channel_upper}] par ({v1}, {v2}): massa(s) nativa(s) {falta} ausente(s) em {path_pattern} -- "
                           f"o pipeline nao calcula massa; a branch precisa estar na tupla (e no `keep:` do paths.yaml)")

    dados_para_fit, combined = {}, {}
    suffix = "_SYM" if symmetrize else ""
    for v1, v2, _skip in pairs_norm:
        if v1 not in raw_numpy_dict or v2 not in raw_numpy_dict:
            continue
        if (symmetrize and v1 != v2 and are_mirrors(v1, v2, channel)
                and vclass(v1, channel) == vclass(v2, channel) == "true"):
            dados_para_fit[f"{v1}_SYM"] = np.concatenate([raw_numpy_dict[v1], raw_numpy_dict[v2]])
            combined[f"{v1}_SYM"] = (v1, v2)
            continue
        dados_para_fit[f"{v1}{suffix}"] = raw_numpy_dict[v1]
        dados_para_fit[f"{v2}{suffix}"] = raw_numpy_dict[v2]

    fit_results_data = {}
    final_params = {}

    for m_var, data_np in dados_para_fit.items():
        if m_var in skip_keys:
            print(f"[INFO] '{m_var}' marcado como skip no config -- nao fita; o veto vai usar o "
                  f"fit do outro lado do par pra essa coluna tambem (fallback).")
            continue
        var_range = tuple(float(v) for v in (mass_range_by_var or {}).get(m_var, mass_range))
        mask = (data_np >= var_range[0]) & (data_np <= var_range[1])
        data_filtered = data_np[mask]
        if len(data_filtered) < 30:
            print(f"[Aviso] '{m_var}' pulado: poucos eventos na janela de massa ({len(data_filtered)}).")
            continue

        obs = zfit.Space(m_var, limits=var_range)
        data_zfit = zfit.Data.from_numpy(obs=obs, array=data_filtered)
        suffix = m_var.replace("B_", "").replace("_SYM", "").replace("_", "")
        var_overrides = (fit_ranges_by_var or {}).get(m_var, {})
        lam_range = var_overrides.get("lambda_bkg", [0.001, -0.1, 0.1])
        var_model = signal_model_by_var.get(m_var, signal_model)

        converged = False
        n_try = 0
        while not converged and n_try < n_retries:
            try:
                start = _retry_start(data_filtered, var_range, mass_guess, n_try)
                mu = zfit.Parameter(f"mean_{suffix}_{n_try}", mass_guess, *start["mu_limits"])
                sig_pdf, sig_params = _build_signal_pdf(var_model, obs, mu, f"{suffix}_{n_try}", var_overrides,
                                                        sigma_scale=start["sigma_scale"])
                lam_init = lam_range[0] if start["lambda"] is None else float(
                    np.clip(start["lambda"], lam_range[1], lam_range[2]))
                lam = zfit.Parameter(f"lambda_bkg_{suffix}_{n_try}", lam_init, lam_range[1], lam_range[2])

                n_evt = len(data_filtered)
                n_sig = zfit.Parameter(f"N_signal_{suffix}_{n_try}", start["n_sig"], 0, n_evt * 1.5)
                n_bkg = zfit.Parameter(f"N_background_{suffix}_{n_try}", start["n_bkg"], 0, n_evt * 1.5)

                bkg_pdf = ShiftingExponential(obs=obs, lambda_=lam, shift=var_range[0])

                model = zfit.pdf.SumPDF([sig_pdf.create_extended(n_sig), bkg_pdf.create_extended(n_bkg)])

                minimizer = zfit.minimize.Minuit(verbosity=0)
                result = minimizer.minimize(zfit.loss.ExtendedUnbinnedNLL(model, data_zfit))
                result.hesse()

                mu_info = result.params[mu] if mu in result.params else {"hesse": {"error": 0.05}}
                if (result.converged or result.valid) and "hesse" not in mu_info:
                    print(f"  [AVISO] '{m_var}' tentativa {n_try}: sem erro de Hesse no mu (fit invalido) -- "
                          + _fit_state(result, {"mu": mu, "lambda": lam, "N_sig": n_sig, "N_bkg": n_bkg,
                                                **sig_params}))
                    n_try += 1
                    continue
                if result.converged or result.valid:
                    m_val = float(mu.value())
                    m_err = float(mu_info["hesse"]["error"])

                    shape = {k: float(p.value()) for k, p in sig_params.items()}
                    w_eff = _sigma_eff(var_model, shape)

                    n_free = 6 if var_model == "double_gauss" else len(result.params)
                    edges = bin_edges(data_filtered, var_range, n_bins)
                    _, _, chi2_ndf = compute_chi2_ndf(data_filtered, model, edges, n_free)

                    if chi2_max is not None and chi2_ndf > chi2_max:
                        print(f"  [AVISO] Fit de '{m_var}' convergiu mas chi2/ndf={chi2_ndf:.2f} > "
                              f"chi2_max={chi2_max:g} -- descartado (sem plot, sem largura no YAML).")
                        n_try += 1
                        continue

                    converged = True
                    fit_results_data[m_var] = {
                        "data": data_filtered, "model": model, "obs": obs, "mass_range": var_range, "edges": edges,
                        "mu": m_val, "mu_err": m_err, "w_eff": w_eff, "chi2_ndf": chi2_ndf,
                        "nsig": float(n_sig.value()), "nbkg": float(n_bkg.value()),
                    }
                    final_params[m_var] = {
                        "mu": m_val, "mu_err": m_err, "sigma_eff": float(w_eff), "chi2_ndf": float(chi2_ndf),
                        **shape,
                    }
                    at_limit = _params_at_limit({"mu": mu, **{k: p for k, p in sig_params.items()
                                                               if k.startswith("sigma")}})
                    if at_limit:
                        final_params[m_var]["at_limit"] = at_limit
                        print(f"  [AVISO] '{m_var}': {', '.join(at_limit)} no limite do fit -- esse fit NAO entra "
                              f"na largura uniforme do notebook/D0_veto_study.ipynb; a janela do pipeline usa o fit assim mesmo (sobreponha em configs/veto/veto_windows.yaml).")
                    if var_model != "double_gauss":
                        final_params[m_var]["signal_model"] = var_model
                    if var_range != tuple(float(v) for v in mass_range):
                        final_params[m_var]["fit_range_mev"] = [var_range[0], var_range[1]]
                    if m_var in combined:
                        final_params[m_var]["fit_of"] = list(combined[m_var])
                    print(f"  [SUCESSO]: Fit de '{m_var}' convergiu na tentativa {n_try} (chi2/ndf={chi2_ndf:.2f})!")
                else:
                    print(f"  [AVISO] '{m_var}' tentativa {n_try}: Minuit nao convergiu -- "
                          + _fit_state(result, {"mu": mu, "lambda": lam, "N_sig": n_sig, "N_bkg": n_bkg,
                                                **sig_params}))
                    n_try += 1
            except Exception:
                print(f"  [ERRO NO PROCESSO DO FIT] Tentativa {n_try} falhou:")
                traceback.print_exc()
                n_try += 1
        if not converged:
            print(f"  [AVISO] '{m_var}': nenhuma das {n_retries} tentativas convergiu -- sem fit proprio.")

    panels = []
    for m_var, info in fit_results_data.items():
        base_var = m_var[:-len("_SYM")] if symmetrize and m_var.endswith("_SYM") else m_var
        title = (_combined_label(*combined[m_var], channel) if m_var in combined
                 else _mass_label_latex(base_var, channel))
        panels.append(dict(info, var=m_var, n_bins=n_bins, mu_decimals=mu_decimals, title=title))

    if collect_panels is not None:
        collect_panels.extend(panels)
    elif panels:
        write_veto_fit_outputs(panels, final_params, channel, save_path, resonance_name)
    else:
        print("\n>>> [AVISO]: Nenhum fit convergiu; nenhum plot/YAML de veto foi gerado.")

    print(f"\n>>> [FIM]: Processamento de veto concluido para o canal {channel_upper}.\n" + "=" * 80)
    return final_params
