"""Corte do BDT pela FOM e pela pureza, fits de massa sem e com o corte, a razao do Dalitz e os .root finais.

  1. fit do dado sem corte (forma do sinal do MC sem peso; cross-feeds do sPlot, ou ajustados aqui com use_splot:
     false) -> janela mu +- n sigma_eff e S0 = sinal do fit na janela;
  2. FoM = S/sqrt(S+B) e pureza = S/(S+B):
       threshold.fom: fit       nas eficiencias de sinal threshold.fit_efficiencies, o dado que passa o corte e
                                ajustado de novo (forma do sinal do MC que passa o mesmo corte); S e B (combinatorio +
                                cross-feeds) sao os rendimentos do fit na janela do passo 1;
       threshold.fom: sideband  S(c) = S0 x fracao do MC de sinal na janela (x threshold.mc_weight) com score > c;
                                B(c) = exponencial ajustada no dado da sideband (channels.<CH>.sideband_mev)
                                extrapolada para a janela (inclinacao do fit sem corte com lambda_fixed, ou reajustada);
     o corte e o da FoM maxima (ou channels.<CH>.threshold_value);
  3. fits de massa sem e com o corte, com o mesmo procedimento, em cada bloco de run (blocos do sPlot) e com todos
     juntos;
  4. Dalitz antes e depois do corte e a razao depois/antes: dado (Dalitz normal) e MC (SDP) sem peso, |m - m_B| < 50 MeV.
Plots (output.threshold_dir): MVA_OUTPUT, FOM, EFFICIENCY, SIG_VS_BKG_EFF, MASS, MASS_FIT (sem/com corte),
DALITZ_MVA_RATIO(_1D) e DALITZ_MVA_1D.
final: cada arquivo de entrada com o score (e SQDP_MPRIME/SQDP_THETAPRIME nos canais nao simetricos; w_total/w_acc no
MC com use_splot), sem corte (output.root_uncut) e/ou so com score > corte (output.root_cut), e o mva_cut_<CH>.yaml.
"""

import os

import numpy as np
import pandas as pd
import yaml

from . import config, kinematics, mva
from .splot import (binned_chi2, data_bounds, fit_crossfeeds, fit_data, fit_signal_mc, plain, sample_tag, sigma_eff,
                    signal_pdf)


def _arrays(cfg, ch, kind, columns):
    import uproot
    files = ch.data_files if kind == "data" else ch.mc_files
    out = {c: [] for c in columns}
    fidx = []
    for i, path in enumerate(files):
        with uproot.open(path) as f:
            arr = f[ch.tree].arrays(columns, library="np")
        for c in columns:
            out[c].append(arr[c])
        fidx.append(np.full(len(arr[columns[0]]), i))
    res = {c: np.concatenate(v) for c, v in out.items()}
    res["_file"] = np.concatenate(fidx)
    return res


def mc_weights(cfg, ch, column):
    import uproot
    files = config.outputs(cfg, ch.name)["splot"][len(ch.data_files):len(ch.data_files) + len(ch.mc_files)]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"threshold {ch.name}: sem os pesos do sPlot {missing}")
    parts = []
    for f in files:
        with uproot.open(f) as fw:
            t = fw["DecayTree"]
            parts.append(t[column].array(library="np") if column in t.keys() else t["w_total"].array(library="np"))
    return np.concatenate(parts).astype(float)


def eff_above(s, w, cuts):
    """Fracao do peso w com score > c, para cada c de cuts."""
    s, w = np.asarray(s, float), np.asarray(w, float)
    o = np.argsort(s)
    cw = np.concatenate([[0.0], np.cumsum(w[o])])
    if not cw[-1]:
        return np.zeros(len(cuts))
    return (cw[-1] - cw[np.searchsorted(s[o], np.asarray(cuts, float), side="right")]) / cw[-1]


def _integral(lam, a, b):
    return (np.expm1(lam * b) - np.expm1(lam * a)) / lam if abs(lam) > 1e-9 else b - a


def sideband_fit(m, sideband, window):
    """Exponencial (lambda em 1/GeV, entre -15 e 0) ajustada por ML no dado da sideband -> (B na janela, lambda)."""
    from iminuit import Minuit
    n = len(m)
    if n < 10:
        return 0.0, float("nan")
    x, L = (np.asarray(m, float) - sideband[0]) / 1e3, (sideband[1] - sideband[0]) / 1e3

    def nll(lam):
        return -(lam * x.sum() - n * np.log(_integral(lam, 0.0, L)))
    mi = Minuit(nll, lam=-2.0)
    mi.errordef = Minuit.LIKELIHOOD
    mi.limits["lam"] = (-15.0, 0.0)
    mi.migrad()
    lam = float(mi.values["lam"])
    a, b = ((w - sideband[0]) / 1e3 for w in window)
    return n * _integral(lam, a, b) / _integral(lam, 0.0, L), lam


def mass_fit(cfg, ch, m_data, m_mc, peaks):
    """Forma do sinal no MC (sem peso) e o fit do dado, com o modelo do canal. -> dict para os plots e o resumo."""
    scfg = cfg["splot"]
    lo, hi = ch.fit_range
    n_bins, nbp, n_ret = int(scfg.get("fit_bins") or 0), int(scfg.get("n_bins_plot", 90)), int(scfg.get("fit_retries", 3))
    mi_mc, sig = fit_signal_mc(m_mc, lo, hi, scfg["signal_mc"], n_bins, n_ret)
    options, bounds = data_bounds(cfg, ch, sig)
    model, mi, dropped = fit_data(m_data, sig, peaks, lo, hi, bounds, n_bins, float(scfg.get("min_crossfeed_yield", 5.0)),
                                  n_ret, options=options, m_b=cfg["b_mass_mev"])
    shape = {p: float(mi.values[p]) for p in model.shape_names}
    Nfit = np.array([mi.values[f"N_{s}"] for s in model.species])
    Nerr = np.array([mi.errors[f"N_{s}"] for s in model.species])
    chi_d = binned_chi2(m_data, lambda x: Nfit @ model.shapes(x, shape) / Nfit.sum(),
                        len(model.shape_names) + len(model.species), lo, hi, nbp)
    chi_mc = binned_chi2(m_mc, lambda x: signal_pdf(x, sig, lo, hi), len(sig), lo, hi, nbp)
    pb = model.param_bounds
    at_limit = {p: shape[p] for p in model.shape_names
                if min(abs(shape[p] - pb[p][1]), abs(pb[p][2] - shape[p])) < 1e-3 * (pb[p][2] - pb[p][1])}
    return {"CH": ch.name, "decay": ch.decay, "xlabel": ch.mass_label + r" [MeV/$c^2$]", "lo": lo, "hi": hi,
            "model": model, "mi": mi, "sig": sig, "shape": shape, "Nfit": Nfit, "N": Nfit, "N_err": Nerr,
            "chi_d": chi_d, "chi_mc": chi_mc, "n_mc": len(m_mc), "sig_valid": bool(mi_mc.valid), "valid": bool(mi.valid),
            "at_limit": at_limit, "dropped": dropped}


def run(cfg, channel, make_plots=True, log=print):
    from . import dalitz

    ch = config.Channel(channel, cfg)
    tcfg = cfg["threshold"]
    lo, hi = ch.fit_range
    mass = config.branch(cfg, "mass", ch.name)
    use_sp = config.use_splot(cfg)
    run_b = config.branch(cfg, "run", ch.name) if use_sp else None
    mom = kinematics.momentum_branches(cfg, ch.name)
    d = _arrays(cfg, ch, "data", [mass] + ([run_b] if run_b else []) + mom)
    mc = _arrays(cfg, ch, "mc", [mass] + mom)
    s_d, s_m = np.concatenate(mva.read_scores(cfg, ch, "data")), np.concatenate(mva.read_scores(cfg, ch, "mc"))
    wmode = config.mc_weight(cfg)
    if wmode == "splot":
        w_m = mc_weights(cfg, ch, "w_total")
    elif wmode:
        w_m = _arrays(cfg, ch, "mc", [wmode])[wmode].astype(float)
    else:
        w_m = np.ones(len(mc[mass]))

    # blocos de run e cross-feeds: do sPlot (use_splot: true), ou todo o dado num bloco e cross-feeds ajustados aqui
    if use_sp:
        with open(config.outputs(cfg, ch.name)["splot"][-1]) as f:
            summ = yaml.safe_load(f)
        blocks, use = summ.get("blocks") or {}, summ.get("use_blocks") or []
        peaks = [(f"xf_{it['source']}", {k: float(v) for k, v in it["values"].items()})
                 for it in summ.get("crossfeeds") or [] if it.get("valid") and it.get("values")]
    else:
        blocks, use = {}, []
        peaks = ([(f"xf_{it['src']}", {k: float(v) for k, v in it["result"]["values"].items()})
                  for it in fit_crossfeeds(cfg, ch) if it["valid"]] if cfg["splot"].get("use_crossfeeds", True) else [])
    log(f"[THRESHOLD {ch.name}] {'blocos do sPlot: ' + str(use) if use else 'sem blocos de run (todo o dado)'} | "
        f"cross-feeds no fit: {[p[0] for p in peaks] or 'nenhum'} | peso do MC: {wmode or 'nenhum'}")
    tags = np.array([sample_tag(f) for f in ch.mc_files], dtype=object)[mc["_file"]]
    blk_d = np.full(len(d[mass]), "", dtype=object)
    blk_m = np.full(len(mc[mass]), "", dtype=object)
    for b in use:
        runs = blocks[b].get("runs")
        blk_d[np.ones(len(blk_d), bool) if runs is None else (d[run_b] >= runs[0]) & (d[run_b] <= runs[1])] = b
        blk_m[np.isin(tags, blocks[b]["mc"])] = b
    use_d = blk_d != "" if use else np.ones(len(blk_d), bool)
    use_m = blk_m != "" if use else np.ones(len(blk_m), bool)
    fit_d, fit_m = (d[mass] > lo) & (d[mass] < hi), (mc[mass] > lo) & (mc[mass] < hi)

    base = mass_fit(cfg, ch, d[mass][fit_d & use_d].astype(float), mc[mass][fit_m & use_m].astype(float), peaks)
    model, shape = base["model"], base["shape"]
    mu = base["sig"]["m0"] + shape["shift"]
    seff = float(sigma_eff(model.signal_params(shape), shape["scale"]))
    nsig = float(tcfg.get("n_sigma_window", 2.0))
    win = (mu - nsig * seff, mu + nsig * seff)
    xs = np.linspace(*win, 2001)
    S0 = float(base["Nfit"][0] * np.trapezoid(model.shapes(xs, shape)[0], xs)) if hasattr(np, "trapezoid") \
        else float(base["Nfit"][0] * np.trapz(model.shapes(xs, shape)[0], xs))

    sb = tuple(float(v) for v in ch.sideband)
    in_sb = (d[mass] > sb[0]) & (d[mass] < sb[1]) & use_d
    m_sb, s_sb = d[mass][in_sb].astype(float), s_d[in_sb]
    B0, lam0 = sideband_fit(m_sb, sb, win)
    r_sb = B0 / len(m_sb) if len(m_sb) else 0.0
    lam_fixed = bool(tcfg.get("lambda_fixed", True))
    mwin = fit_m & use_m & (mc[mass] > win[0]) & (mc[mass] < win[1]) & (w_m > 0)
    wmc, smc = w_m[mwin], s_m[mwin]
    n_eff_win = float(wmc.sum() ** 2 / (wmc ** 2).sum()) if (wmc ** 2).sum() > 0 else 0.0
    if n_eff_win < 0.05 * len(wmc):
        log(f"[THRESHOLD {ch.name}] AVISO: N efetivo do MC na janela = {n_eff_win:.0f} de {len(wmc)} -- a eficiencia do "
            f"sinal sai em degraus; confira os pesos do sPlot")
    start, stop, n = tcfg.get("scan", [0.0, 0.98, 50])
    rows = []
    for c in np.linspace(float(start), float(stop), int(n)):
        eps = float(wmc[smc > c].sum() / wmc.sum())
        sel = s_sb > c
        B, lam = (float(sel.sum()) * r_sb, lam0) if lam_fixed else sideband_fit(m_sb[sel], sb, win)
        S = S0 * eps
        rows.append({"cut": float(c), "eff_sig": eps, "eff_sideband": float(sel.mean()) if len(sel) else 0.0, "S": S,
                     "B": B, "lambda_gev": lam, "n_sideband": int(sel.sum()),
                     "FoM": S / np.sqrt(S + B) if S + B > 0 else 0.0, "purity": S / (S + B) if S + B > 0 else 0.0})
    sc_sb = pd.DataFrame(rows)
    grid = np.linspace(0.0, 1.0, 401)
    sc, fom0, B0_fit = sc_sb, float(sc_sb.loc[0, "FoM"]), None
    fom_mode = str(tcfg.get("fom", "sideband")).lower()
    if fom_mode == "fit":
        from joblib import Parallel, delayed
        trap = getattr(np, "trapezoid", None) or np.trapz

        def win_yields(r):
            vals = r["Nfit"] * trap(r["model"].shapes(xs, r["shape"]), xs, axis=1)
            return float(vals[0]), float(vals[1:].sum())

        S0_fit, B0_fit = win_yields(base)
        fom0 = S0_fit / np.sqrt(S0_fit + B0_fit) if S0_fit + B0_fit > 0 else 0.0
        o = np.argsort(-smc)
        cw = np.cumsum(wmc[o]) / wmc.sum()
        effs = tcfg.get("fit_efficiencies", [0.995, 0.99, 0.98, 0.97, 0.96, 0.95, 0.93, 0.90, 0.85, 0.80])
        cuts_fit = sorted({round(float(smc[o][min(int(np.searchsorted(cw, float(e))), len(smc) - 1)]), 4) for e in effs})

        def fit_at(c):
            r = mass_fit(cfg, ch, d[mass][fit_d & use_d & (s_d > c)].astype(float),
                         mc[mass][fit_m & use_m & (s_m > c)].astype(float), peaks)
            S, B = win_yields(r)
            return {"cut": float(c), "eff_sig": float(wmc[smc > c].sum() / wmc.sum()),
                    "eff_sideband": float((s_sb > c).mean()) if len(s_sb) else 0.0, "S": S, "B": B,
                    "FoM": S / np.sqrt(S + B) if S + B > 0 else 0.0, "purity": S / (S + B) if S + B > 0 else 0.0,
                    "chi2_ndf": r["chi_d"][0] / r["chi_d"][1], "valid": r["valid"]}

        sc = pd.DataFrame(Parallel(n_jobs=max(1, min(len(cuts_fit), int(cfg.get("n_threads", 8)))), prefer="threads")(
            delayed(fit_at)(c) for c in cuts_fit)).sort_values("cut").reset_index(drop=True)
        log(f"[THRESHOLD {ch.name}] FoM pelo fit: B na janela pelo fit sem corte {B0_fit:.0f} "
            f"({B0_fit / max(B0, 1e-9):.2f}x o da sideband); {len(sc)} fits nos cortes {cuts_fit}")
    ib = int(np.argmax(sc["FoM"].to_numpy()))
    best = sc.iloc[ib]
    plateau = sc.loc[sc["FoM"] >= 0.99 * best["FoM"], "cut"]
    cut = float(ch.threshold_value) if ch.threshold_value is not None else float(best["cut"])
    eff_at_cut = {"signal": float(eff_above(smc, wmc, [cut])[0]),
                  "background": float(eff_above(s_sb, np.ones(len(s_sb)), [cut])[0]) if len(s_sb) else None}

    out = config.outputs(cfg, ch.name)["threshold"][0]
    out_dir = os.path.dirname(out)
    os.makedirs(out_dir, exist_ok=True)
    fits = []
    groups = ([(b, blk_d == b, blk_m == b) for b in use] if tcfg.get("fits_per_block", True) and len(use) > 1 else [])
    groups.append(("all", use_d, use_m))
    for b, gd, gm in groups:
        for tag, cd, cm in (("before", np.ones(len(s_d), bool), np.ones(len(s_m), bool)), ("after", s_d > cut, s_m > cut)):
            r = base if (b == "all" and tag == "before") else mass_fit(
                cfg, ch, d[mass][fit_d & gd & cd].astype(float), mc[mass][fit_m & gm & cm].astype(float), peaks)
            fits.append({"block": b, "fit": tag, "N_sig": float(r["Nfit"][0]), "N_sig_error": float(r["N_err"][0]),
                         "chi2_ndf": r["chi_d"][0] / r["chi_d"][1], "valid": r["valid"], "at_limit": r["at_limit"]})
            if make_plots:
                from . import validation
                label = "no BDT cut" if tag == "before" else f"BDT > {cut:.2f}"
                r = dict(r, decay=f"{ch.decay} ({'all runs' if b == 'all' else b}, {label})")
                validation._one(os.path.join(out_dir, f"MASS_FIT_{ch.name}_{tag}{'' if b == 'all' else '_' + b}.pdf"),
                                validation.plot_data_fit, r)
            log(f"[THRESHOLD {ch.name}] fit {b} {tag}: N_sig = {fits[-1]['N_sig']:.0f}, "
                f"chi2/ndf = {fits[-1]['chi2_ndf']:.2f}, no limite: {r['at_limit']}")

    # Dalitz antes e depois do corte e a razao depois/antes: dado e MC SEM peso, na janela |m - m_B| < 50 MeV.
    dz_rows = None
    window_mev = float(tcfg.get("dalitz_mass_window_mev", 50.0))
    mb0 = float(cfg["b_mass_mev"])
    dw = use_d & (np.abs(d[mass] - mb0) < window_mev)
    mw_ = use_m & (np.abs(mc[mass] - mb0) < window_mev)
    if make_plots and dw.any() and mw_.any():
        samples = {"data": ("Data", dalitz.variables(pd.DataFrame({k: d[k][dw] for k in mom}), cfg, ch),
                            np.ones(int(dw.sum())), s_d[dw] > cut),
                   "mc": ("MC", dalitz.variables(pd.DataFrame({k: mc[k][mw_] for k in mom}), cfg, ch),
                          np.ones(int(mw_.sum())), s_m[mw_] > cut)}
        dz_rows = dalitz.plot_cut_ratio(cfg, ch, samples, f"BDT > {cut:.2f}",
                                        os.path.join(out_dir, f"DALITZ_MVA_RATIO_{ch.name}.pdf"),
                                        os.path.join(out_dir, f"DALITZ_MVA_RATIO_1D_{ch.name}.pdf"), window_mev=window_mev,
                                        out_hist=os.path.join(out_dir, f"DALITZ_MVA_1D_{ch.name}.pdf"),
                                        bins=tuple(tcfg.get("dalitz_bins", [100, 50])),
                                        ratio_bins=tuple(tcfg.get("dalitz_ratio_bins", [25, 24])),
                                        bins_1d=int(tcfg.get("dalitz_1d_bins", 20)))

    res = {"channel": ch.name, "score_branch": cfg["mva"].get("score_branch", "XGB_PROB"),
           "window_mev": list(win), "base_fit_valid": base["valid"], "S0": S0, "sideband_mev": list(sb),
           "lambda_gev": lam0, "lambda_fixed": lam_fixed, "B0": B0, "mc_n_eff_window": n_eff_win,
           "fom": fom_mode, "B0_fit": B0_fit,
           "best_cut": {k: best[k] for k in ("cut", "eff_sig", "eff_sideband", "S", "B", "FoM", "purity")},
           "fom_no_cut": float(fom0),
           "plateau_99": [float(plateau.min()), float(plateau.max())] if len(plateau) else None,
           "cut": cut, "cut_source": "channels.threshold_value" if ch.threshold_value is not None else "FoM maxima",
           "eff_at_cut": eff_at_cut, "use_splot": use_sp, "mc_weight": wmode, "crossfeeds": [p[0] for p in peaks],
           "fits": fits, "dalitz_ratio": dz_rows, "scan": sc_sb.to_dict(orient="records"),
           "scan_fit": sc.to_dict(orient="records") if fom_mode == "fit" else None}
    with open(out, "w") as f:
        yaml.safe_dump(plain(res), f, sort_keys=False)
    if make_plots:
        from . import plots
        roc = ((eff_above(s_sb, np.ones(len(s_sb)), grid), eff_above(smc, wmc, grid),
                (eff_at_cut["background"], eff_at_cut["signal"])) if len(s_sb) else None)
        plots.threshold(cfg, ch, sc, ib, cut, out_dir, d[mass].astype(float), s_d, sc_eff=sc_sb, roc=roc,
                        mva_out=(s_m[fit_m & use_m], s_d, d[mass].astype(float), config.background_range(cfg, ch)[0]))
    log(f"[THRESHOLD {ch.name}] janela {win[0]:.0f}-{win[1]:.0f} MeV | sideband {sb[0]:.0f}-{sb[1]:.0f} MeV | "
        f"melhor corte {best['cut']:.2f}: FoM {best['FoM']:.1f} (sem corte {sc.loc[0, 'FoM']:.1f}) | corte usado {cut:.3f}")
    return res


def _extra_columns(cfg, ch, kind, i, path, score):
    """Colunas novas de um arquivo: o score; SQDP_MPRIME e SQDP_THETAPRIME (canal nao simetrico, do par sq_pair, como no
    Analysis/MVA); no MC com use_splot, w_total e w_acc do sPlot."""
    import uproot
    cols = {cfg["mva"].get("score_branch", "XGB_PROB"): np.asarray(score, np.float64)}
    if not ch.fold:
        from . import dalitz
        mom = kinematics.momentum_branches(cfg, ch.name)
        with uproot.open(path) as f:
            arr = f[ch.tree].arrays(mom, library="np")
        v = dalitz.variables(pd.DataFrame(arr), cfg, ch)
        cols["SQDP_MPRIME"], cols["SQDP_THETAPRIME"] = (np.asarray(v[k], np.float64) for k in ("SQDP_MPRIME", "SQDP_THETA"))
    if kind == "mc" and config.use_splot(cfg):
        wfile = config.outputs(cfg, ch.name)["splot"][len(ch.data_files) + i]
        with uproot.open(wfile) as f:
            t = f["DecayTree"]
            for col in ("w_total", "w_acc"):
                if col in t.keys():
                    cols[col] = t[col].array(library="np").astype(np.float64)
    return cols


def _write(path, tree, extra, targets):
    """Copia path (branches de tamanho fixo) + extra para cada (saida, corte) de targets numa passada so: corte None =
    todos os candidatos, senao so os com score > corte. -> (N lido, {saida: N gravado}, branches nao copiadas)."""
    import uproot
    score_name = next(iter(extra))                          # a primeira coluna de extra e o score
    with uproot.open(path) as fin:
        t = fin[tree]
        for k, v in extra.items():
            if len(v) != t.num_entries:
                raise RuntimeError(f"{path}: {t.num_entries} candidatos x {len(v)} valores de {k} -- refaca o apply/sPlot")
        empty = t.arrays(library="np", entry_stop=0)
        keep = [n for n, v in empty.items() if v.dtype != object and n not in extra]
        if not keep:
            raise RuntimeError(f"{path}: nenhuma branch de tamanho fixo para copiar")
        types = {n: np.dtype((empty[n].dtype, empty[n].shape[1:])) if empty[n].ndim > 1 else empty[n].dtype for n in keep}
        types |= {k: np.float64 for k in extra}
        tmp = {out: out + ".tmp" for out, _ in targets}
        for out in tmp:
            os.makedirs(os.path.dirname(out), exist_ok=True)
        files = {out: uproot.recreate(p) for out, p in tmp.items()}
        try:
            for f in files.values():
                f.mktree(tree, types)
            n_in, n_out, offset = 0, {out: 0 for out, _ in targets}, 0
            for arrs in t.iterate(keep, library="np", step_size="300 MB"):
                k = len(arrs[keep[0]])
                chunk = {n: arrs[n] for n in keep} | {c: v[offset:offset + k] for c, v in extra.items()}
                for out, c in targets:
                    sel = np.ones(k, bool) if c is None else chunk[score_name] > c
                    files[out][tree].extend({n: v[sel] for n, v in chunk.items()})
                    n_out[out] += int(sel.sum())
                offset += k
                n_in += k
        finally:
            for f in files.values():
                f.close()
    for out, p in tmp.items():
        os.replace(p, out)
    return n_in, n_out, sorted(set(empty) - set(keep) - set(extra))


def final(cfg, channel, log=print):
    """Cada arquivo de entrada com o score (+ SQDP nos nao simetricos, + pesos do sPlot no MC): sem corte em
    output.root_uncut e, com steps.apply_threshold, so os candidatos com score > corte em output.root_cut; o resumo
    (corte, de onde veio, N antes/depois, eficiencias, arquivos) em mva_cut_<CH>.yaml."""
    ch = config.Channel(channel, cfg)
    c = config.cut_value(cfg, ch)
    branch = cfg["mva"].get("score_branch", "XGB_PROB")
    scores = mva.read_scores(cfg, ch, "data") + mva.read_scores(cfg, ch, "mc")
    fp = config.final_paths(cfg, ch)
    if c is None:
        source = None
    elif ch.threshold_value is not None:
        source = f"channels.{ch.name}.threshold_value"
    else:
        source = config.outputs(cfg, ch.name)["threshold"][0]
    report = {"channel": ch.name, "score_branch": branch, "cut": c, "query": None if c is None else f"{branch} > {c}",
              "cut_source": source, "files": [], "efficiency": {}}
    for idx, (path, kind, score, out_u, out_c) in enumerate(zip(ch.data_files + ch.mc_files, fp["kind"], scores,
                                                                fp["uncut"], fp["cut"])):
        i = idx - (len(ch.data_files) if kind == "mc" else 0)
        targets = [(o, cc) for o, cc in ((out_u, None), (out_c, c)) if o]
        n_pass = int((np.asarray(score) > c).sum()) if c is not None else None
        row = {"input": path, "kind": kind, "n_before": int(len(score)), "n_after": n_pass, "uncut": out_u, "cut": out_c}
        if targets:
            extra = _extra_columns(cfg, ch, kind, i, path, score)
            _, n_out, dropped = _write(path, ch.tree, extra, targets)
            log(f"[FINAL {ch.name}] {os.path.basename(path)}: {len(score)} candidatos"
                + (f" -> {out_u} (sem corte)" if out_u else "")
                + (f" | {branch} > {c:.3f}: {n_out[out_c]} -> {out_c}" if out_c else "")
                + (f" | colunas novas {list(extra)}" if len(extra) > 1 else "")
                + (f"; branches de tamanho variavel nao copiadas: {dropped}" if dropped else ""))
        report["files"].append(row)
    for kind in ("data", "mc"):
        rows = [r for r in report["files"] if r["kind"] == kind]
        n0 = sum(r["n_before"] for r in rows)
        n1 = sum(r["n_after"] for r in rows) if c is not None else None
        report["efficiency"][kind] = {"n_before": n0, "n_after": n1,
                                      "efficiency": (n1 / n0 if n0 else 0.0) if n1 is not None else None}
    os.makedirs(os.path.dirname(fp["report"]), exist_ok=True)
    with open(fp["report"], "w") as f:
        yaml.safe_dump(plain(report), f, sort_keys=False)
    log(f"[FINAL {ch.name}] resumo em {fp['report']}")
    return [p for p in fp["uncut"] + fp["cut"] if p] + [fp["report"]]


