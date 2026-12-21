"""Checagem do veto do D0 de um canal (so leitura, uproot + numpy -- nada aqui filtra arquivo do pipeline).

Le o L3 (dado e MC, todas as amostras) e o veto aplicado (RESULTS_<CH>/VETO/veto_effective_<CH>.yaml) e grava:

  RESULTS_<CH>/VETO/veto_check_<CH>.yaml
      eficiencia no MC (sinal), na sideband (fundo) e no dado inteiro de cada veto:
        applied  = o veto aplicado (uniforme + ponte)
        no_strip = so as janelas normais (mu +- n sigma), sem a strip
        run2     = |m - m_D0| > 30 MeV (true) e > 60 MeV (misID)
        fit      = a janela do fit proprio de cada variavel (mu +- n sigma_eff), so p/ comparar
      a strip: em cada variavel com ponte, eventos (dado, janela do B, depois dos dois vetos SEM ponte) na faixa que
      a ponte corta e numa faixa de controle de mesma largura do outro lado da janela -- strip/controle ~ 1 = so
      espaco de fase; >> 1 = sobra de D0
      a conferencia com o L4 gravado (o numero de eventos depois do veto tem que bater)
  RESULTS_<CH>/VETO/D0_veto_dalitz_<CH>_m13.pdf, _m23.pdf
      Dalitz do dado (janela do B) com zoom em m^2_13 e m^2_23 em volta do D0: antes do veto | depois so dos vetos
      normais (sem a strip) | depois do veto completo (com a strip).
"""

import os

import numpy as np
import yaml

from . import channels as chreg
from . import datasets, masses, veto_config, veto_uniform

TREE = "DecayTree"
STEP = "200 MB"
D0_GEV2 = (chreg.D0_MASS_MEV / 1000.0) ** 2


def _outside(m, lo, hi):
    """Passa o veto (fora de (lo, hi)); NaN nao passa, como no Filter do pipeline."""
    return (m < lo) | (m > hi)


def check_channel(channel, results_root=None, paths_config=None, cfg=None, effective=None, make_pdf=True):
    import uproot

    ch = chreg.assert_veto_allowed(channel, "checagem do veto").name
    results_root = results_root if results_root is not None else datasets.results_root(paths_config)
    cfg = cfg or veto_config.load_settings()
    chk = cfg["check"]
    out_dir = os.path.join(results_root, f"RESULTS_{ch}", "VETO")
    eff_path = os.path.join(out_dir, f"veto_effective_{ch}.yaml")
    if effective is None:
        with open(eff_path) as f:
            effective = yaml.safe_load(f) or {}
    entries = effective.get("entries") or []
    if not entries:
        raise ValueError(f"{eff_path}: sem entries -- rode o veto antes")
    windows = veto_config.applied_windows(effective)
    run2 = {v: (chreg.D0_MASS_MEV - float(chk["run2_windows_mev"][veto_uniform.vclass(v, ch)]),
                chreg.D0_MASS_MEV + float(chk["run2_windows_mev"][veto_uniform.vclass(v, ch)])) for v in windows}
    fitw = {v: (w["lo_mev"], w["hi_mev"]) for v, w in (effective.get("fit_windows") or {}).items()}
    plain = {}
    for e in effective.get("uniform_entries") or entries:
        lo, hi = (e["plain_lo_mev"], e["plain_hi_mev"]) if e.get("bridge") else (e["lo_mev"], e["hi_mev"])
        for v in e.get("variables") or [e["variable"]]:
            plain.setdefault(v, (float(lo), float(hi)))
    plain = {v: plain.get(v, w) for v, w in windows.items()}
    vetoes = {"applied": windows, "no_strip": plain, "run2": run2}
    if fitw and any(fitw.get(v, w) != w for v, w in windows.items()):
        vetoes["fit"] = {v: fitw.get(v, windows[v]) for v in windows}   # so com override: o veto so do fit
    infos = {v: veto_uniform.parse(v, ch) for v in windows}
    species = chreg.get(ch).species
    bridged = [e for e in (effective.get("uniform_entries") or entries) if e.get("bridge")]
    strips = []
    for e in bridged:
        lo0, hi0 = float(e["plain_lo_mev"]), float(e["plain_hi_mev"])
        for side, b in e["bridge"].items():
            if not (isinstance(b, dict) and "end_mev" in b):
                continue
            end = float(b["end_mev"])
            if side == "up" and end > hi0:
                strip, ctrl = (hi0, end), (lo0 - (end - hi0), lo0)
            elif side == "down" and end < lo0:
                strip, ctrl = (end, lo0), (hi0, hi0 + (lo0 - end))
            else:
                continue
            strips.append({"variable": e["variable"], "side": side, "strip_mev": [round(strip[0], 2), round(strip[1], 2)],
                           "control_mev": [round(ctrl[0], 2), round(ctrl[1], 2)], "edge_mev": b["edge_mev"]})

    sb = [float(x) for x in datasets.mass_windows(channel=ch, paths_config=paths_config)["sideband"]]
    mb_win = float(chk["b_mass_window_mev"])
    zoom = [float(x) for x in chk["zoom_gev2"]]
    nb = int(chk["dalitz_bins"])
    m_b_max = chreg.B_MASS_MEV + mb_win
    s_max = {pair: ((m_b_max - chreg.MASS_MEV[species[({1, 2, 3} - set(pair)).pop() - 1]]) / 1000.0) ** 2
             for pair in ((1, 3), (2, 3))}
    edges = {"s13_zoom": np.linspace(zoom[0], zoom[1], nb // 4 + 1), "s23_zoom": np.linspace(zoom[0], zoom[1], nb // 4 + 1),
             "s13": np.linspace(0, s_max[(1, 3)], nb + 1), "s23": np.linspace(0, s_max[(2, 3)], nb + 1),
             "m": np.linspace(1600.0, 2200.0, 241)}
    stages = ("before", "no_strip", "applied")
    hists = {st: {"x13": np.zeros((len(edges["s13_zoom"]) - 1, len(edges["s23"]) - 1)),
                  "x23": np.zeros((len(edges["s13"]) - 1, len(edges["s23_zoom"]) - 1))} for st in stages}
    m_hists = {st: {v: np.zeros(len(edges["m"]) - 1) for v in windows if infos[v]["class"] == "true"} for st in stages}

    counts = {kind: {"total": 0, **{k: 0 for k in vetoes}} for kind in ("mc", "sideband", "data")}
    strip_n = [{"strip": 0, "control": 0, "strip_mc": 0, "control_mc": 0} for _ in strips]
    col_b, col13, col23 = (masses.channel_mass(ch), masses.channel_pair_mass(ch, (1, 3)),
                           masses.channel_pair_mass(ch, (2, 3)))
    cols = list(dict.fromkeys([col_b, col13, col23] + list(windows)))        # massas NATIVAS da tupla (MeV)
    files = {kind: datasets.dataset_files(ch, "L3", kind, results_root, paths_config) for kind in ("data", "mc")}
    for kind in ("data", "mc"):
        missing = [f for f in files[kind] if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f"{ch}: L3 {kind} nao encontrado: {missing}")
        for arrs in uproot.iterate([f"{f}:{TREE}" for f in files[kind]], cols, step_size=STEP, library="np"):
            mb = np.asarray(arrs[col_b], dtype=np.float64)
            ms = {v: np.asarray(arrs[v], dtype=np.float64) for v in windows}
            passed = {}
            for name, win in vetoes.items():
                ok = np.ones(len(mb), dtype=bool)
                for v, (lo, hi) in win.items():
                    ok &= _outside(ms[v], lo, hi)
                passed[name] = ok
            groups = [("mc", np.ones(len(mb), dtype=bool))] if kind == "mc" else \
                [("data", np.ones(len(mb), dtype=bool)), ("sideband", mb > sb[0])]
            for g, sel in groups:
                counts[g]["total"] += int(sel.sum())
                for name, ok in passed.items():
                    counts[g][name] += int((sel & ok).sum())
            in_b = np.abs(mb - chreg.B_MASS_MEV) < mb_win
            base = in_b & passed["no_strip"]
            for i, s in enumerate(strips):
                m = ms[s["variable"]]
                ins = base & (m > s["strip_mev"][0]) & (m < s["strip_mev"][1])
                inc = base & (m > s["control_mev"][0]) & (m < s["control_mev"][1])
                key = "" if kind == "data" else "_mc"
                strip_n[i]["strip" + key] += int(ins.sum())
                strip_n[i]["control" + key] += int(inc.sum())
            if kind == "data" and make_pdf:
                s13 = (np.asarray(arrs[col13], dtype=np.float64) / 1000.0) ** 2
                s23 = (np.asarray(arrs[col23], dtype=np.float64) / 1000.0) ** 2
                for st, ok in (("before", in_b), ("no_strip", in_b & passed["no_strip"]),
                               ("applied", in_b & passed["applied"])):
                    hists[st]["x13"] += np.histogram2d(s13[ok], s23[ok], bins=(edges["s13_zoom"], edges["s23"]))[0]
                    hists[st]["x23"] += np.histogram2d(s13[ok], s23[ok], bins=(edges["s13"], edges["s23_zoom"]))[0]
                    for v in m_hists[st]:
                        m_hists[st][v] += np.histogram(ms[v][ok], bins=edges["m"])[0]

    def eff(kind, name):
        tot = counts[kind]["total"]
        return round(counts[kind][name] / tot, 6) if tot else None

    report = {
        "channel": ch, "source": effective.get("source"),
        "level": "L3 (todas as amostras)", "sideband": f"m > {sb[0]:.0f} MeV", "b_mass_window_mev": mb_win,
        "efficiency": {name: {"mc": eff("mc", name), "sideband": eff("sideband", name), "data": eff("data", name)}
                       for name in vetoes},
        "counts": counts,
        "strip": [dict(s, **n, strip_over_control=(round(n["strip"] / n["control"], 3) if n["control"] else None))
                  for s, n in zip(strips, strip_n)],
        "windows_mev": {name: {v: [round(lo, 2), round(hi, 2)] for v, (lo, hi) in w.items()} for name, w in vetoes.items()},
    }
    l4 = os.path.join(results_root, f"RESULTS_{ch}", "SELECTION", f"apply_L4_{ch}.yaml")
    if os.path.exists(l4):
        with open(l4) as f:
            rep = yaml.safe_load(f) or {}
        tot = ((rep.get("samples") or {}).get("data") or {}).get("TOTAL") or {}
        same = tot.get("n_input") == counts["data"]["total"] and tot.get("n_output") == counts["data"]["applied"]
        report["l4_check"] = {"l4_report": l4, "l4_data_in": tot.get("n_input"), "l4_data_out": tot.get("n_output"),
                              "here_data_in": counts["data"]["total"], "here_data_out": counts["data"]["applied"],
                              "ok": bool(same)}
        if not same:
            print(f"[AVISO] {ch}: a contagem do veto aqui ({counts['data']['total']} -> {counts['data']['applied']}) "
                  f"nao bate com o L4 gravado ({tot.get('n_input')} -> {tot.get('n_output')}) -- L4 desatualizado?")
    path = os.path.join(out_dir, f"veto_check_{ch}.yaml")
    with open(path, "w") as f:
        yaml.dump(report, f, default_flow_style=False, sort_keys=False, width=1000)
    print(f"[INFO] {ch}: checagem do veto em {path}")
    for s in report["strip"]:
        print(f"   strip {s['variable']} ({s['side']}) {s['strip_mev']}: {s['strip']} eventos | controle "
              f"{s['control_mev']}: {s['control']} | strip/controle = {s['strip_over_control']}")
    for name, e in report["efficiency"].items():
        print(f"   {name:9s}: MC {e['mc']}  sideband {e['sideband']}  dado {e['data']}")
    pdf = None
    if make_pdf:
        pdf = os.path.join(out_dir, f"D0_veto_dalitz_{ch}.pdf")
        pdf = _plot(ch, hists, m_hists, edges, effective, strips, report, pdf)
    return {"yaml": path, "pdf": pdf, "report": report}


_STAGE_TITLES = {"before": "before the veto", "no_strip": "after the veto without the strip",
                 "applied": "after the full veto (with the strip)"}


def _plot(ch, hists, m_hists, edges, effective, strips, report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    from .plotting import grid_header

    sp = chreg.get(ch).species
    tex = chreg.LATEX_SPECIES
    lab13 = rf"$m^2_{{13}}({tex[sp[0]]}\,{tex[sp[2]]})$ [GeV$^2$]"
    lab23 = rf"$m^2_{{23}}({tex[sp[1]]}\,{tex[sp[2]]})$ [GeV$^2$]"
    windows = veto_config.applied_windows(effective)
    by_var = {e["variable"]: e for e in (effective.get("uniform_entries") or effective.get("entries") or [])}
    plt.rcParams.update({"font.size": 30})
    outs = []
    for key, xe, ye, xl, yl, zoom_axis in (("x13", edges["s13_zoom"], edges["s23"], lab13, lab23, "x"),
                                           ("x23", edges["s13"], edges["s23_zoom"], lab13, lab23, "y")):
        vmax = max(h[key].max() for h in hists.values()) or 1
        fig, axs = plt.subplots(1, 3, figsize=(45, 14), constrained_layout=True)
        for ax, st in zip(axs, ("before", "no_strip", "applied")):
            h = hists[st][key]
            im = ax.pcolormesh(xe, ye, np.where(h > 0, h, np.nan).T, norm=LogNorm(vmin=1, vmax=vmax), cmap="viridis")
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.text(0.03, 0.03, _STAGE_TITLES[st], transform=ax.transAxes, ha="left", va="bottom",
                    bbox=dict(fc="white", ec="black", boxstyle="round,pad=0.3"))
            pair = "13" if zoom_axis == "x" else "23"
            line = ax.axvline if zoom_axis == "x" else ax.axhline
            for v in windows:
                e = by_var.get(v, {})
                if e.get("class") != "true" or e.get("pair") != pair:
                    continue
                lo, hi = (e["plain_lo_mev"], e["plain_hi_mev"]) if e.get("bridge") else windows[v]
                for m in (lo, hi):
                    line((float(m) / 1000.0) ** 2, color="#d62728", lw=3, ls="--")
                for b in (e.get("bridge") or {}).values():
                    if isinstance(b, dict) and "end_mev" in b:
                        line((float(b["end_mev"]) / 1000.0) ** 2, color="#ff8c00", lw=3, ls=":")
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color="#d62728", lw=3, ls="--", label="veto window")]
        if any(e.get("bridge") for e in by_var.values()):
            handles.append(Line2D([], [], color="#ff8c00", lw=3, ls=":", label="end of the strip"))
        axs[0].legend(handles=handles, loc="upper right", fontsize=24, frameon=True, facecolor="white", framealpha=0.9)
        fig.colorbar(im, ax=axs, shrink=0.8, label="candidates")
        grid_header(fig, ch, fontsize=36)
        name = out.replace('.pdf', f"_m{'13' if zoom_axis == 'x' else '23'}.pdf")
        fig.savefig(name, bbox_inches='tight')
        plt.close(fig)
        outs.append(name)
    print(f"[INFO] {ch}: Dalitz do veto em {outs}")
    return outs
