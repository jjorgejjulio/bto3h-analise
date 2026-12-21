"""Fit final de UM canal: forma do sinal no MC de cada bloco de run, peakings, fit simultaneo por bloco de run x carga
(final_fit/catfit.py) e as projecoes: todas as cargas, B- | B+, cada bloco e cada carga ajustada sozinha."""

import os
import traceback

import numpy as np

from final_fit import catfit, config


def _sample(path):
    base = os.path.basename(path)
    return base.split("__", 1)[1][:-5] if "__" in base else base[:-5]


def _keys(path, tree):
    import uproot
    with uproot.open(path) as f:
        return set(f[tree].keys())


def _read(files, tree, mass, optional):
    """bmass.read com a massa e as branches de optional que existem no primeiro arquivo."""
    from fits import bmass
    keys = _keys(files[0], tree)
    return bmass.read(files, [mass] + [b for b in optional if b in keys], tree)


def _plots(path, res, nb, **kw):
    for log in (False, True):
        catfit.plot(path.format(log="_log" if log else ""), res, n_bins=nb, log=log, **kw)


def run_channel(cfg):
    from fits import bmass
    from utils_selections import runblocks

    ch, mass, tree = cfg["channel"], cfg["mass_branch"], cfg["tree"]
    dirs = cfg["dirs"]
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    mcfg = bmass.load_config()
    lo, hi = bmass.channel_setup(ch, mcfg)["range"]
    nb = int(mcfg.get("plot_bins", 100))
    n_fit = int(mcfg.get("fit_bins", 1000))
    starts = [float(f) for f in mcfg.get("peak_start_fractions", [0.02, 0.10])]
    pl = cfg["plot"]
    show = {"show_yield": pl.get("show_yield", True), "show_a_raw": pl.get("show_a_raw", True)}
    data_files, mc_files = config.files(cfg["data"]), config.files(cfg["mc"])
    print(f"\n{'#' * 80}\n# FIT FINAL [{ch}]  {lo:.0f}-{hi:.0f} MeV\n#   dado: {cfg['data']}\n#   MC:   {cfg['mc']}\n{'#' * 80}")

    qb = cfg["charge_branch"] if cfg["charge_branch"] in _keys(data_files[0], tree) else "B_ID"
    d = _read(data_files, tree, mass, [qb, "RUNNUMBER"])
    if qb not in d:
        raise KeyError(f"{data_files[0]}: sem {cfg['charge_branch']} nem B_ID para separar B- e B+")
    mcd = _read(mc_files, tree, mass, ["w_mc"])
    d_samples, m_samples = [_sample(f) for f in data_files], [_sample(f) for f in mc_files]

    blocks = {}
    if "RUNNUMBER" in d:
        pol_d = np.array([runblocks.polarity(d_samples[i]) for i in d["_file"]], dtype=object)
        blocks = runblocks.from_splot(ch) or runblocks.automatic(
            {p: d["RUNNUMBER"][pol_d == p] for p in set(pol_d) if p}, m_samples)
        blk_d = runblocks.assign(d["RUNNUMBER"], pol_d, blocks)
    else:
        blk_d = np.full(len(d[mass]), "", dtype=object)
    blk_m = np.array([m_samples[i] if m_samples[i] in blocks else "" for i in mcd["_file"]], dtype=object)
    use_m = blk_m != "" if blocks else np.ones(len(blk_m), bool)

    weighted = cfg["signal_mc_weight"] and "w_mc" in mcd
    w_all = mcd["w_mc"].astype(float) if weighted else None

    def signal_shape(sel_m):
        return bmass.fit_signal_mc(mcd[mass][sel_m].astype(float), lo, hi, mcfg,
                                   w=None if w_all is None else w_all[sel_m])

    sig = signal_shape(use_m)
    m_mc = mcd[mass][use_m].astype(float)
    w_mc = None if w_all is None else w_all[use_m]
    print(f"[FIT {ch}] MC de sinal: {sig['n']} candidatos ({'w_mc, n_eff = %.0f' % sig['n_eff'] if weighted else 'sem peso'}"
          f"{', amostras ' + str(sorted(blocks)) if blocks else ''}), mu = {sig['values']['m0']:.2f} MeV, "
          f"sigma_eff = {sig['sigma_eff_mev']:.2f} MeV, chi2/ndf = {sig['chi2_ndf']:.2f}, valido = {sig['valid']}")
    for log in (False, True):
        bmass.plot_signal_mc(os.path.join(dirs["control"], f"FIT_MC_SIGNAL_{ch}{'_log' if log else ''}.pdf"), m_mc, sig,
                             ch, nb, log, w=w_mc)
    peaks = bmass.fit_peaks(ch, "final", None, mcfg)
    for pk in peaks:
        bmass.plot_peak(os.path.join(dirs["control"], f"FIT_PEAK_{pk['src']}_to_{ch}.pdf"), pk, ch)

    inr = (d[mass] > lo) & (d[mass] < hi)
    m, blk_d = d[mass][inr].astype(float), blk_d[inr]
    q = np.where(np.sign(d[qb][inr].astype(float)) < 0, "minus", "plus")
    print(f"[FIT {ch}] dado: {len(m)} candidatos | B-: {int((q == 'minus').sum())} | B+: {int((q == 'plus').sum())} "
          f"(carga: {qb})")

    tails = tuple(bmass.channel_setup(ch, mcfg)["float_tails"])
    tails += tuple(t for t in cfg["extra_float_tails"].get(ch, ()) if t not in tails)

    # fit de todas as cargas e todos os blocos: escolhe o combinatorio (exp | exp2) e tira os peakings sem rendimento
    res_all = bmass.fit(bmass.Model(ch, sig["values"], peaks, lo, hi, mcfg, tails=tails), m, mcfg)
    comb, peaks_used = res_all.model.comb, res_all.model.peaks
    print(f"[FIT {ch}] fit de partida (todas as cargas e blocos): chi2/ndf = {res_all.summary(nb)['chi2_ndf']:.2f}, "
          f"combinatorio {comb}, peakings {[p['src'] for p in peaks_used]}")

    names = [b for b in blocks if (blk_d == b).any()] if blocks else []
    if not names:
        names, blk_d, blk_m = ["all"], np.full(len(m), "all", dtype=object), np.where(use_m, "all", "")
    models, block_fits, block_sig = {}, {}, {}
    for b in names:
        sig_b = signal_shape(blk_m == b) if len(names) > 1 else sig
        mb = bmass.Model(ch, sig_b["values"], peaks_used, lo, hi, mcfg, comb=comb, tails=tails)
        models[b], block_sig[b] = mb, sig_b
        block_fits[b] = bmass._best_single(mb, m[blk_d == b], n_fit, None, starts)
        print(f"[FIT {ch}] bloco {b}: MC {sig_b['n']} (chi2/ndf {sig_b['chi2_ndf']:.2f}) | dado {int((blk_d == b).sum())} "
              f"| fit de partida chi2/ndf = {block_fits[b].summary(nb)['chi2_ndf']:.2f}")

    groups = {"category": cfg["per_category"], "charge": cfg["per_charge"], "block": cfg["per_block"]}
    data = {(b, c): m[(blk_d == b) & (q == c)] for b in names for c in catfit.CHARGES}

    def run_fit(cats):
        """Fit das categorias cats; invalido com parametros por bloco, refeito com eles comuns aos blocos."""
        sub = {k: data[k] for k in cats}
        res = None
        for grp in (groups, groups | {"block": ()}) if groups["block"] else (groups,):
            cf = catfit.CatFit(models, sub, grp)
            fixed = {k: v for k, v in cfg["fixed"].items() if k in cf.names}
            r = catfit.fit(models, sub, grp, mcfg, start=cf.start_from(block_fits), fixed=fixed)
            if res is not None:
                print(f"[FIT {ch}] fit com {list(groups['block'])} por bloco invalido; refeito com eles comuns aos "
                      f"blocos: valido = {r.valid}")
            res = r if res is None or r.valid else res
            if res.valid:
                break
        return res

    sim = run_fit(list(data))
    s_sim = sim.summary(nb)
    _plots(os.path.join(dirs["mass"], f"FIT_SIMULTANEOUS_{ch}{{log}}.pdf"), sim, nb, parts=catfit.CHARGES, **show)
    _plots(os.path.join(dirs["mass"], f"FIT_ALL_{ch}{{log}}.pdf"), sim, nb, show_yield=show["show_yield"])
    print(f"[FIT {ch}] simultaneo bloco x carga: chi2/ndf = {s_sim['chi2_ndf']:.2f} | valido = {sim.valid} | "
          f"no limite: {sim.at_limit}")

    per_block = {}
    for b in names:
        row = s_sim["per_block"][b]
        per_block[b] = row | {"runs": list(blocks.get(b, ())), "signal_mc": block_sig[b]}
        if cfg["fit_per_block"] and len(names) > 1:
            lab = runblocks.label(b, blocks)
            lines = [lab.split(" (", 1)[0], lab.split(" (", 1)[1].rstrip(")")] if " (" in lab else [lab]
            _plots(os.path.join(dirs["blocks"], f"FIT_ALL_{ch}_{b}{{log}}.pdf"), sim, nb, blocks=[b],
                   box_lines={"all": lines}, show_yield=show["show_yield"])
        print(f"[FIT {ch}] bloco {b}: N_sig = {row['N_sig']['all']['value']:.0f} | mu(B-) = {row['mu']['minus']:.2f}, "
              f"mu(B+) = {row['mu']['plus']:.2f} | chi2/ndf = {row['chi2_ndf']:.2f}")

    separate = {}
    if cfg["separate_charges"]:
        for part, txt in (("minus", r"$B^-$ only"), ("plus", r"$B^+$ only")):
            r = run_fit([k for k in data if k[1] == part])
            separate[part] = r.summary(nb) | {"mu_mean": dict(zip(("value", "error"), r.mu_of(part)))}
            _plots(os.path.join(dirs["charges"], f"FIT_{part.upper()}_ONLY_{ch}{{log}}.pdf"), r, nb, parts=(part,),
                   box_lines={part: [txt]}, show_yield=show["show_yield"])
        dmu = separate["minus"]["mu_mean"]["value"] - separate["plus"]["mu_mean"]["value"]
        edmu = float(np.hypot(separate["minus"]["mu_mean"]["error"], separate["plus"]["mu_mean"]["error"]))
        separate["dmu_minus_plus_mev"] = {"value": dmu, "error": edmu}
        print(f"[FIT {ch}] B- e B+ separados: mu(B-) - mu(B+) = {dmu:.2f} +- {edmu:.2f} MeV | chi2/ndf "
              f"{separate['minus']['chi2_ndf']:.2f} / {separate['plus']['chi2_ndf']:.2f}")

    a = s_sim["A_raw"]["sig"]
    out = {"channel": ch, "range_mev": [lo, hi], "data": data_files, "mc": mc_files, "charge_branch": qb,
           "signal_mc_weight": bool(weighted), "run_blocks": {b: list(v) for b, v in blocks.items()},
           "float_tails": list(tails),
           "simultaneous": {"per_category": list(cfg["per_category"]), "per_charge": list(cfg["per_charge"]),
                            "per_block": list(cfg["per_block"]), "fixed": cfg["fixed"]},
           "A_raw": a, "N_sig": {"all": s_sim["yields"]["all"]["sig"], "B_minus": s_sim["yields"]["minus"]["sig"],
                                 "B_plus": s_sim["yields"]["plus"]["sig"]},
           "chi2_ndf": s_sim["chi2_ndf"], "signal_mc": sig,
           "peaks": [{"source": pk["src"], "file": pk["file"], "n_mc": int(pk["m"].size), "values": pk["values"],
                      "valid": pk["fit"]["valid"], "in_model": pk["name"] in res_all.model.species} for pk in peaks],
           "fit_simultaneous": s_sim, "fit_per_block": per_block, "fit_separate_charges": separate,
           "start_fit_all": res_all.summary(nb)}
    bmass.write_yaml(cfg["summary_yaml"], out)

    if cfg["dalitz"]:
        try:
            from final_fit import dalitz
            dalitz.plot_dalitz_by_charge(cfg, dirs["dalitz"])
        except Exception:
            print(f"[AVISO] Dalitz por carga ({ch}) pulado -- o fit esta salvo:")
            traceback.print_exc()

    print(f"\n[FIT {ch}] N_sig = {s_sim['yields']['all']['sig']['value']:.0f} +- "
          f"{s_sim['yields']['all']['sig']['error']:.0f} | A_raw = {a['value']:.4f} +- {a['error']:.4f} | "
          f"chi2/ndf = {s_sim['chi2_ndf']:.2f} | valido: {sim.valid} | {cfg['results_dir']}")
    return out
