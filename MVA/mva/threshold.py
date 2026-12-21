"""Etapa threshold: o corte no score pela FOM e pela pureza, os fits de massa sem e com o corte e a razao do Dalitz
com/sem corte.

  1. fit do dado sem corte (fits/bmass.py, forma do sinal do MC sem peso) -> janela mu +- n sigma_eff e S0 = sinal
     do fit na janela;
  2. FOM = S/sqrt(S+B) e pureza = S/(S+B):
       fom: fit       nas eficiencias de sinal threshold.fit_efficiencies, o dado que passa o corte e ajustado de novo
                      (forma do sinal do MC que passa o mesmo corte); S e B (combinatorio + peakings) sao os
                      rendimentos do fit na janela do passo 1;
       fom: sideband  S(c) = S0 x fracao do MC de sinal na janela (x w_mc) com score > c; B(c) = exponencial
                      ajustada na sideband do dado, extrapolada para a janela (inclinacao do fit sem corte com
                      lambda_fixed, ou reajustada a cada corte);
     o corte e o da FOM maxima (ou channels.<CH>.cut);
  3. fits de massa sem e com o corte, com o mesmo procedimento, em cada bloco de run e com todos juntos;
  4. Dalitz antes e depois do corte e a eficiencia por bin relativa a total (eps_bin / eps_total): dado (Dalitz
     normal) e MC (SDP) sem peso, na janela |m - m_B| < mass_window_mev; a razao em 1D e as distribuicoes 1D antes/depois
     com a razao embaixo. So isso de novo, sem fits: python mva_pipeline.py --channel <CH> --replot dalitz.
Plots: FOM_PURITY, EFFICIENCY, SIG_VS_BKG_EFF (eficiencia do sinal x do fundo, com o ponto do corte), COMB_EFF
(fom: fit), massa sem/com corte, DALITZ_MVA_RATIO(_1D) e DALITZ_MVA_1D.
"""

import os
import traceback

import numpy as np

from mva import plots


def _integral(lam, a, b):
    """Integral de exp(lam x) de a a b (x em GeV)."""
    return (np.expm1(lam * b) - np.expm1(lam * a)) / lam if abs(lam) > 1e-9 else b - a


def window_yields(res, window):
    """{especie: rendimento do fit dentro da janela (MeV)}."""
    from utils_selections import massfit
    g = np.linspace(float(window[0]), float(window[1]), 2001)
    _, comps = res.density(g)
    return {k: float(massfit._trapz(v, g)) for k, v in comps.items()}


def eff_above(s, w, cuts):
    """Fracao do peso w com score > c, para cada c de cuts."""
    s, w = np.asarray(s, float), np.asarray(w, float)
    o = np.argsort(s)
    cw = np.concatenate([[0.0], np.cumsum(w[o])])
    if not cw[-1]:
        return np.zeros(len(cuts))
    return (cw[-1] - cw[np.searchsorted(s[o], np.asarray(cuts, float), side="right")]) / cw[-1]


def cut_for_efficiency(s, w, eff):
    """Corte no score que deixa a fracao eff do peso w."""
    o = np.argsort(-np.asarray(s, float))
    cw = np.cumsum(np.asarray(w, float)[o]) / np.sum(w)
    return float(np.asarray(s, float)[o][min(int(np.searchsorted(cw, eff)), len(s) - 1)])


def window_fraction(lam, sideband, window):
    """Integral da exponencial na janela / integral na sideband (MeV)."""
    L = (sideband[1] - sideband[0]) / 1e3
    a, b = ((w - sideband[0]) / 1e3 for w in window)
    return _integral(lam, a, b) / _integral(lam, 0.0, L)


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
    return n * window_fraction(lam, sideband, window), lam


def _sideband(cfg, ch):
    from utils_selections import datasets
    if cfg.get("sideband_mev"):
        return tuple(float(v) for v in cfg["sideband_mev"])
    mw = datasets.load_paths().get("mass_windows") or {}
    sb = ((mw.get("channels") or {}).get(ch) or {}).get("sideband_mev") or mw.get("sideband_mev")
    if not sb:
        raise ValueError(f"[THRESHOLD {ch}] sem sideband: channels.{ch}.sideband_mev no mva.yaml ou mass_windows no paths.yaml")
    return tuple(float(v) for v in sb)


def _safe(name, ch, fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except Exception:
        print(f"[AVISO] {name} de {ch} falhou (o resto segue):")
        traceback.print_exc()
        return None


def _blocks(cfg, d, mc):
    """Blocos de run (os do sPlot) e quais candidatos de dado e de MC estao neles."""
    from utils_selections import runblocks
    s_data, s_mc = cfg["samples"]["data"], cfg["samples"]["mc"]
    pol_d = np.array([runblocks.polarity(s_data[i]) for i in d["_file"]], dtype=object)
    blocks = runblocks.from_splot(cfg["channel"]) or runblocks.automatic(
        {p: d["RUNNUMBER"][pol_d == p] for p in set(pol_d) if p}, s_mc)
    blk_d = runblocks.assign(d["RUNNUMBER"], pol_d, blocks)
    blk_m = np.array([s_mc[i] if s_mc[i] in blocks else "" for i in mc["_file"]], dtype=object)
    use_d = blk_d != "" if blocks else np.ones(len(blk_d), bool)
    use_m = blk_m != "" if blocks else np.ones(len(blk_m), bool)
    return blocks, blk_d, blk_m, use_d, use_m


def dalitz_ratio(cfg, d, mc, use_d, use_m, cut):
    """Dalitz antes e depois do corte e a eficiencia por bin relativa a total: dado e MC SEM peso, na janela
    |m - m_B| < mass_window_mev do dalitz.yaml. DALITZ_MVA_RATIO(_1D) e DALITZ_MVA_1D."""
    from utils_selections import dalitz as dz
    ch, branch, mass, th, out = cfg["channel"], cfg["score_branch"], cfg["mass_branch"], cfg["threshold"], cfg["dirs"]["threshold"]
    dcfg = dz.load_config()
    mb0, mwin = float(dcfg["m_b_mev"]), float(dcfg["mass_window_mev"])
    dw = use_d & (np.abs(d[mass] - mb0) < mwin)
    mw_ = use_m & (np.abs(mc[mass] - mb0) < mwin)
    samples = {"data": ("Data", dz.momentum_variables({k: d[k][dw] for k in dz.MOMENTA}, ch, dcfg, dtf=True),
                        np.ones(int(dw.sum())), d[branch][dw] > cut),
               "mc": ("MC", dz.momentum_variables({k: mc[k][mw_] for k in dz.MOMENTA}, ch, dcfg),
                      np.ones(int(mw_.sum())), mc[branch][mw_] > cut)}
    return _safe("razao do Dalitz", ch, dz.plot_cut_ratio, ch, dcfg, samples, f"BDT > {cut:.2f}",
                 os.path.join(out, f"DALITZ_MVA_RATIO_{ch}.pdf"), os.path.join(out, f"DALITZ_MVA_RATIO_1D_{ch}.pdf"),
                 out_hist=os.path.join(out, f"DALITZ_MVA_1D_{ch}.pdf"),
                 ratio_bins=tuple(th.get("dalitz_ratio_bins", [25, 24])), bins_1d=int(th.get("dalitz_1d_bins", 20)))


def replot_dalitz_ratio(cfg):
    """So o DALITZ_MVA_RATIO(_1D) e o DALITZ_MVA_1D, com o corte (cut_used) do threshold_<CH>.yaml: le o APPLY, sem
    refazer fits, FOM nem o yaml."""
    import yaml
    from fits import bmass
    from utils_selections import dalitz as dz
    with open(cfg["threshold_yaml"]) as f:
        cut = float(yaml.safe_load(f)["cut_used"])
    mass, branch, tree = cfg["mass_branch"], cfg["score_branch"], cfg["tree"]
    os.makedirs(cfg["dirs"]["threshold"], exist_ok=True)
    d = bmass.read(cfg["apply"]["data"], [mass, branch, "RUNNUMBER"] + dz.MOMENTA, tree)
    mc = bmass.read(cfg["apply"]["mc"], [mass, branch] + dz.MOMENTA, tree)
    _, _, _, use_d, use_m = _blocks(cfg, d, mc)
    print(f"[THRESHOLD {cfg['channel']}] Dalitz com/sem o corte BDT > {cut:.4f} (cut_used do {cfg['threshold_yaml']})")
    return dalitz_ratio(cfg, d, mc, use_d, use_m, cut)


def run_threshold(cfg):
    import uproot
    from fits import bmass
    from utils_selections import dalitz as dz
    from utils_selections import runblocks

    ch, branch, mass, tree = cfg["channel"], cfg["score_branch"], cfg["mass_branch"], cfg["tree"]
    th = cfg["threshold"]
    mcfg = bmass.load_config()
    lo, hi = bmass.channel_setup(ch, mcfg)["range"]
    nsig = float(th.get("window_nsigma", 2.0))
    out = cfg["dirs"]["threshold"]
    os.makedirs(out, exist_ok=True)

    weighted = bool(cfg["mc_weights"])
    with uproot.open(cfg["apply"]["mc"][0]) as f:
        has_acc = "w_acc" in f[tree].keys()
    d = bmass.read(cfg["apply"]["data"], [mass, branch, "RUNNUMBER"] + dz.MOMENTA, tree)
    mc = bmass.read(cfg["apply"]["mc"], [mass, branch] + dz.MOMENTA + (["w_mc"] if weighted else [])
                    + (["w_acc"] if has_acc else []), tree)

    blocks, blk_d, blk_m, use_d, use_m = _blocks(cfg, d, mc)
    fit_d = (d[mass] > lo) & (d[mass] < hi)
    fit_m = (mc[mass] > lo) & (mc[mass] < hi)
    print(f"[THRESHOLD {ch}] blocos: {blocks or 'nenhum (todo o dado)'}")

    ind, inm = fit_d & use_d, fit_m & use_m
    md, sd = d[mass][ind].astype(float), d[branch][ind]
    mm, sm = mc[mass][inm].astype(float), mc[branch][inm]
    wm = mc["w_mc"][inm].astype(float) if weighted else np.ones(len(mm))

    sig = bmass.fit_signal_mc(mm, lo, hi, mcfg)
    peaks = bmass.fit_peaks(ch, "final", None, mcfg)
    base = bmass.fit(bmass.Model(ch, sig["values"], peaks, lo, hi, mcfg), md, mcfg)
    wlo, whi = base.window(nsig)
    s0 = base.window_yields(nsig)["sig"]

    sb = _sideband(cfg, ch)
    in_sb = (d[mass] > sb[0]) & (d[mass] < sb[1]) & use_d
    m_sb, s_sb = d[mass][in_sb].astype(float), d[branch][in_sb]
    b0, lam0 = sideband_fit(m_sb, sb, (wlo, whi))
    r_sb = b0 / len(m_sb) if len(m_sb) else 0.0
    lam_fixed = bool(th.get("lambda_fixed", True))
    print(f"[THRESHOLD {ch}] sem corte: janela {wlo:.1f}-{whi:.1f} MeV, S0 = {s0:.0f} | sideband {sb[0]:.0f}-{sb[1]:.0f} "
          f"MeV: {len(m_sb)} candidatos, lambda = {lam0:.2f}/GeV -> B = {b0:.0f} | "
          f"lambda {'fixo' if lam_fixed else 'reajustado a cada corte'}")

    mc_win = (mm > wlo) & (mm < whi)
    s_mw, w_mw = sm[mc_win], wm[mc_win]
    n_eff_win = float(w_mw.sum() ** 2 / (w_mw ** 2).sum()) if (w_mw ** 2).sum() > 0 else 0.0
    print(f"[THRESHOLD {ch}] MC de sinal na janela: {len(w_mw)} candidatos, N efetivo {n_eff_win:.0f}")
    if n_eff_win < 0.05 * len(w_mw):
        print(f"[THRESHOLD {ch}] AVISO: poucos eventos do MC carregam quase todo o w_mc -- a eficiencia do sinal "
              f"(e a FOM) sai em degraus; confira os pesos do sPlot (splot_summary, reweighter)")
    start, stop, n = th.get("scan", [0.0, 0.98, 50])
    rows = []
    for c in np.linspace(float(start), float(stop), int(n)):
        frac_mc = float(w_mw[s_mw > c].sum() / w_mw.sum())
        sel = s_sb > c
        B, lam = (float(sel.sum()) * r_sb, lam0) if lam_fixed else sideband_fit(m_sb[sel], sb, (wlo, whi))
        S = frac_mc * s0
        rows.append({"cut": float(c), "frac_MC": frac_mc, "frac_B": float(sel.mean()) if len(sel) else 0.0,
                     "S": S, "B": B, "lambda_gev": lam, "n_sideband": int(sel.sum()),
                     "FOM": S / np.sqrt(S + B) if S + B > 0 else 0.0, "purity": S / (S + B) if S + B > 0 else 0.0})
    nb = int(mcfg.get("plot_bins", 100))
    fom_mode = str(th.get("fom", "sideband")).lower()
    rows_fom, b0_fit, fom0 = rows, None, s0 / np.sqrt(s0 + b0) if s0 + b0 > 0 else 0.0
    if fom_mode == "fit":
        from joblib import Parallel, delayed
        wy0 = window_yields(base, (wlo, whi))
        b0_fit = sum(v for k, v in wy0.items() if k != "sig")
        comb0 = wy0["comb"]
        fom0 = wy0["sig"] / np.sqrt(wy0["sig"] + b0_fit) if wy0["sig"] + b0_fit > 0 else 0.0
        effs = th.get("fit_efficiencies", [0.995, 0.99, 0.98, 0.97, 0.96, 0.95, 0.93, 0.90, 0.85, 0.80])
        cuts_fit = sorted({round(cut_for_efficiency(s_mw, w_mw, float(e)), 4) for e in effs})
        quiet = lambda *a, **k: None

        def fit_at(c):
            sig_c = bmass.fit_signal_mc(mm[sm > c], lo, hi, mcfg)
            res = bmass.fit(bmass.Model(ch, sig_c["values"], peaks, lo, hi, mcfg), md[sd > c], mcfg, log=quiet)
            wy = window_yields(res, (wlo, whi))
            S, B = wy["sig"], sum(v for k, v in wy.items() if k != "sig")
            return {"cut": float(c), "frac_MC": float(w_mw[s_mw > c].sum() / w_mw.sum()),
                    "frac_B": float((s_sb > c).mean()) if len(s_sb) else 0.0, "S": S, "B": B, "B_comb": wy["comb"],
                    "frac_comb_window": wy["comb"] / comb0 if comb0 > 0 else float("nan"),
                    "FOM": S / np.sqrt(S + B) if S + B > 0 else 0.0, "purity": S / (S + B) if S + B > 0 else 0.0,
                    "chi2_ndf": res.summary(nb, nsig)["chi2_ndf"], "valid": bool(res.valid)}

        rows_fom = Parallel(n_jobs=max(1, min(len(cuts_fit), int(cfg["n_threads"]))), prefer="threads")(
            delayed(fit_at)(c) for c in cuts_fit)
        print(f"[THRESHOLD {ch}] FOM pelo fit: B na janela pelo fit sem corte {b0_fit:.0f} "
              f"({b0_fit / max(b0, 1e-9):.2f}x o da sideband); {len(rows_fom)} fits nos cortes {cuts_fit}")
    best = max(rows_fom, key=lambda r: r["FOM"])
    cut = cfg["cut"] if cfg["cut"] is not None else best["cut"]
    print(f"[THRESHOLD {ch}] FOM ({fom_mode}) sem corte {fom0:.1f}, maxima {best['FOM']:.1f} no corte "
          f"{best['cut']:.3f} (pureza {best['purity']:.4f}); corte usado: {cut:.3f}")

    st = plots.style()
    _safe("plot FOM_PURITY", ch, plots.fom_purity, st, ch, rows_fom, out, branch)
    _safe("plot EFFICIENCY", ch, plots.efficiency, st, ch, rows, out, branch, cut, cfg["cut"] is not None)
    grid = np.linspace(0.0, 1.0, 401)
    eff_at_cut = {"signal": float(eff_above(s_mw, w_mw, [cut])[0]),
                  "background": float(eff_above(s_sb, np.ones(len(s_sb)), [cut])[0]) if len(s_sb) else None}
    if len(s_sb):
        _safe("plot SIG_VS_BKG_EFF", ch, plots.signal_vs_background, st, ch,
              eff_above(s_sb, np.ones(len(s_sb)), grid), eff_above(s_mw, w_mw, grid),
              (eff_at_cut["background"], eff_at_cut["signal"]), out, branch, cut, cfg["cut"] is not None)
    if fom_mode == "fit":
        _safe("plot COMB_EFF", ch, plots.comb_efficiency, st, ch, rows_fom, out, branch, cut)

    groups = ([(b, blk_d == b, blk_m == b) for b in blocks] if th.get("fits_per_block", True) and blocks else [])
    groups.append(("all", use_d, use_m))
    pass_d, pass_m = d[branch] > cut, mc[branch] > cut
    fits, after_all = [], None
    for b, gd, gm in groups:
        for tag, cd, cm in (("before", np.ones(len(pass_d), bool), np.ones(len(pass_m), bool)), ("after", pass_d, pass_m)):
            if b == "all" and tag == "before":
                res, sig_b = base, sig
            else:
                sig_b = bmass.fit_signal_mc(mc[mass][fit_m & gm & cm].astype(float), lo, hi, mcfg)
                res = bmass.fit(bmass.Model(ch, sig_b["values"], peaks, lo, hi, mcfg),
                                d[mass][fit_d & gd & cd].astype(float), mcfg)
            if b == "all" and tag == "after":
                after_all = res
            line = "no BDT cut" if tag == "before" else f"BDT > {cut:.2f}"
            box = [line] if b == "all" else [runblocks.label(b, blocks), line]
            sfx = "" if b == "all" else f"_{b}"
            for log in (False, True):
                _safe("plot da massa", ch, bmass.plot_result,
                      os.path.join(out, f"mass_{tag}_cut_{ch}{sfx}{'_log' if log else ''}.pdf"), res,
                      box_lines={"all": box}, n_bins=nb, log=log)
            s = res.summary(nb, nsig)
            fits.append({"block": b, "fit": tag, "n_data": int(len(res.data["all"])),
                         "N_sig": s["yields"]["all"]["sig"], "chi2_ndf": s["chi2_ndf"], "mu": res.values["mu"],
                         "scale": res.values["scale"], "valid": res.valid,
                         "at_limit": {p: res.values[p] for p in res.at_limit}, "signal_mc_chi2_ndf": sig_b["chi2_ndf"]})
            print(f"[THRESHOLD {ch}] fit {b} {tag}: N_sig = {s['yields']['all']['sig']['value']:.0f} | "
                  f"chi2/ndf = {s['chi2_ndf']:.3f} | no limite: {fits[-1]['at_limit']}")

    dalitz_rows = dalitz_ratio(cfg, d, mc, use_d, use_m, cut)

    bmass.write_yaml(cfg["threshold_yaml"], {
        "channel": ch, "score_branch": branch, "window_nsigma": nsig, "window_mev": [wlo, whi], "S0": s0,
        "sideband_mev": list(sb), "lambda_gev": lam0, "lambda_fixed": lam_fixed, "B0": b0, "fom": fom_mode,
        "B0_fit": b0_fit, "fom_no_cut": fom0, "purity_no_cut": s0 / (s0 + b0) if s0 + b0 > 0 else 0.0,
        "scan_fit": rows_fom if fom_mode == "fit" else None,
        "best_cut": best["cut"], "best": best, "cut_used": cut, "eff_at_cut": eff_at_cut,
        "cut_source": "mva.yaml (channels.cut)" if cfg["cut"] is not None else "FOM maxima",
        "run_blocks": {b: list(v) for b, v in blocks.items()},
        "fit_before_cut": base.summary(nb, nsig), "fit_after_cut": after_all.summary(nb, nsig) if after_all else None,
        "fits": fits, "dalitz_ratio": dalitz_rows, "signal_mc": sig, "scan": rows})
    return best
