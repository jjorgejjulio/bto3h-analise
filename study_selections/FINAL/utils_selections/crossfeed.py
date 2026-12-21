"""Amostras de cross-feed ORIGEM -> DESTINO e fits das massas refletidas (configs/crossfeed/crossfeed.yaml explica a
regra fisica)."""

import datetime
import glob
import os

import numpy as np
import yaml

from . import branches
from . import channels as chreg
from . import datasets, effective_selection, masses, massfit
from .persist import snapshot_options, verify_root
from .reconstruction import open_input, reconstruct
from .selection_chain import apply_stages
from .truth import truth_options

FINAL_DIR = datasets.FINAL_DIR
DEFAULT_CONFIG = os.path.join(FINAL_DIR, "configs", "crossfeed", "crossfeed.yaml")
TREE = "DecayTree"
CONTROL_COLUMNS = (tuple(f"{p}_{v}" for p in ("B", "p1", "p2", "p3") for v in ("P", "PT", "ETA"))
                   + tuple(f"P{i}_PID_{v}" for i in (1, 2, 3) for v in ("KPI", "PIK"))
                   + tuple(f"p{i}_{v}" for i in (1, 2, 3) for v in ("PROBNN_K", "PROBNN_PI", "PID_K"))
                   + ("KAON_IN_P2",))


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f) or {}
    seen = set()
    for p in cfg.get("produce") or []:
        src, dst = chreg.get(p["src"]), chreg.get(p["dst"])
        if src.name == dst.name:
            raise ValueError(f"crossfeed.yaml: par {src.name}->{dst.name} (origem = destino)")
        if src.tree_group != dst.tree_group:
            raise ValueError(f"crossfeed.yaml: {src.name}->{dst.name} cruza arvores ({src.tree_group}/{dst.tree_group})")
        if (src.name, dst.name) in seen:
            raise ValueError(f"crossfeed.yaml: par repetido {src.name}->{dst.name}")
        seen.add((src.name, dst.name))
    for dst, srcs in (cfg.get("use_in_fits") or {}).items():
        for s in srcs or []:
            if (chreg.get(s).name, chreg.get(dst).name) not in seen:
                raise ValueError(f"crossfeed.yaml: use_in_fits.{dst} usa {s}, mas o par {s}->{dst} nao esta em produce")
    return cfg


def pairs(cfg=None, src=None, dst=None):
    """Pares (src, dst) na ordem obrigatoria (destino, depois origem)."""
    cfg = cfg or load_config()
    out = [(chreg.get(p["src"]).name, chreg.get(p["dst"]).name) for p in cfg.get("produce") or []]
    if src:
        out = [p for p in out if p[0] == chreg.get(src).name]
    if dst:
        out = [p for p in out if p[1] == chreg.get(dst).name]
    order = {c: i for i, c in enumerate(chreg.CHANNEL_ORDER)}
    return sorted(out, key=lambda p: (order[p[1]], order[p[0]]))


def fit_sources(dst, cfg=None):
    """Origens cujo cross-feed entra nos fits do destino (use_in_fits), na ordem obrigatoria."""
    cfg = cfg or load_config()
    return chreg.ordered((cfg.get("use_in_fits") or {}).get(chreg.get(dst).name) or [])


def mass_branch(dst):
    """Massa do MC de origem na hipotese do destino: coluna NATIVA da tupla (KPIPI -> B_M_Kpipi)."""
    return masses.channel_mass(dst)


def metadata_path(src, dst, kind, paths_config=None):
    return os.path.splitext(datasets.crossfeed_sample_path(src, dst, kind, paths_config))[0] + ".yaml"


def _final_expressions(dst, cfg, results_root, paths_config):
    stages = datasets.post_pid_loose(dst, paths_config)
    out = []
    for st in stages:
        rec = effective_selection.load(dst, st, results_root, paths_config)
        out.append((st, rec.get("expression") or "", rec.get("source"), effective_selection.path(dst, st, results_root, paths_config)))
    return out


def produce(src, kind="study", cfg=None, paths_config=None, results_root=None, dsts=None):
    """Produz as amostras <SRC>_<DST> (kind = study | final) de todos os destinos de `src`."""
    import ROOT

    cfg = cfg or load_config()
    src = chreg.get(src).name
    todo = [d for (s, d) in pairs(cfg, src=src) if not dsts or d in {chreg.get(x).name for x in dsts}]
    if not todo:
        print(f"[INFO] cross-feed: nenhum destino para a origem {src}")
        return []
    results_root = results_root if results_root is not None else datasets.results_root(paths_config)
    settings = datasets.input_settings(src, paths_config)
    files_mc = datasets.all_input_files(src, "mc", paths_config)
    sel = datasets.selection_settings(paths_config)
    topts = truth_options(sel["mc_truth"])

    raw, aliases = open_input(files_mc, settings["mc_tree"], settings["schema"])
    booked = []
    for dst in todo:
        node, steps = reconstruct(raw, dst, is_mc=True, truth_channel=src, truth_mode="physical", truth_opts=topts)
        stage_list = datasets.channel_stages(dst, paths_config)
        if stage_list[-1]["name"] != "pid_loose":
            raise ValueError(f"selection.stages precisa terminar em pid_loose (veio {stage_list[-1]['name']})")
        nodes, applied = apply_stages(node, dst, stage_list, paths_config)
        cur = nodes["pid_loose"]
        counts = [("input", steps[0][2].Count()), ("mc_truth_src", node.Count())]
        counts += [(name, n.Count()) for name, n in nodes.items()]
        extra = []
        if kind == "final":
            for st, expr, source, rec_path in _final_expressions(dst, cfg, results_root, paths_config):
                if expr:
                    branches.require(cur, branches.identifiers(expr), f"cross-feed {src}->{dst}: {st}")
                    cur = cur.Filter(expr, st)
                counts.append((st, cur.Count()))
                extra.append({"stage": st, "expression": expr, "source": source, "record": rec_path})
        out = datasets.crossfeed_sample_path(src, dst, kind, paths_config)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        opts = snapshot_options(lazy=True)
        if hasattr(ROOT.RDF, "ESnapshotOutputFormat"):
            opts.fOutputFormat = ROOT.RDF.ESnapshotOutputFormat.kTTree
        have = set(branches.columns(cur))
        cols = list(dict.fromkeys([mass_branch(dst)] + list(masses.channel_columns(dst).values())
                                  + [c for c in CONTROL_COLUMNS if c in have]))
        snap = cur.Snapshot(TREE, out + ".tmp", cols, opts)
        booked.append({"dst": dst, "out": out, "snap": snap, "counts": counts, "applied": applied, "extra": extra,
                       "truth": steps[1][1], "columns": cols})

    print(f"[INFO] cross-feed {kind}: {src} -> {', '.join(b['dst'] for b in booked)} ({len(files_mc)} arquivo(s) de MC)")
    booked[0]["snap"].GetValue()
    written = []
    for b in booked:
        b["snap"].GetValue()
        verify_root(b["out"] + ".tmp", TREE, b["counts"][-1][1].GetValue())
        os.replace(b["out"] + ".tmp", b["out"])
        counts = {name: int(c.GetValue()) for name, c in b["counts"]}
        n_truth = counts["mc_truth_src"]
        meta = {
            "source": src, "destination": b["dst"], "kind": kind, "file": b["out"], "tree": TREE,
            "branches": b["columns"], "units": "MeV/c^2",
            "rule": "MC verdadeiro da origem (truth physical) reconstruido e selecionado como o destino",
            "truth_matching_source": b["truth"],
            "selection_destination": {k: v for k, v in b["applied"].items()},
            "selection_destination_after_pid_loose": b["extra"],
            "counts": counts,
            "efficiency_wrt_truth": {k: (v / n_truth if n_truth else None) for k, v in counts.items() if k not in ("input",)},
            "mc_files": files_mc, "mc_tree": settings["mc_tree"], "schema": settings["schema"],
            "written": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        with open(metadata_path(src, b["dst"], kind, paths_config), "w") as f:
            yaml.dump(meta, f, default_flow_style=False, sort_keys=False)
        last = list(counts)[-1]
        print(f"  {src}->{b['dst']} [{kind}]: {counts['mc_truth_src']} verdadeiros -> {counts[last]} selecionados "
              f"({(counts[last] / n_truth if n_truth else 0):.4%}) -> {b['out']}")
        written.append(b["out"])
    return written


STAGE_LABELS = {"mc_truth_src": "truth", "jpsi_veto": "J/psi veto", "HLT1": "HLT1", "loose_sel": "ghost, ProbNN mu, e",
                "vertex_kinematics": "vertex/kin.",
                "pid_loose": "PID loose", "pid_tight": "PID tight", "veto": "veto"}


def efficiency_table_dir(paths_config=None, results_root=None):
    rr = results_root if results_root is not None else datasets.results_root(paths_config)
    return os.path.join(rr, "CROSSFEED_EFFICIENCY")


def efficiency_table_files(kind, paths_config=None, results_root=None):
    d = efficiency_table_dir(paths_config, results_root)
    return {ext: os.path.join(d, f"crossfeed_efficiency_{kind}.{ext}") for ext in ("yaml", "csv", "pdf")}


def efficiency_table(kind="study", cfg=None, paths_config=None, results_root=None, dsts=None):
    """Eficiencia do MC de cada ORIGEM nos cortes do DESTINO (do metadata das amostras <SRC>_<DST>):
    eff(etapa) = candidatos que passam ate a etapa / MC verdadeiro da origem, cumulativa. Uma linha por par.
    -> {"yaml", "csv", "pdf"} em <results_root>/CROSSFEED_EFFICIENCY/."""
    cfg = cfg or load_config()
    want = {chreg.get(d).name for d in dsts} if dsts else None
    rows, stages = [], []
    for src, dst in pairs(cfg):
        if want and dst not in want:
            continue
        meta_path = metadata_path(src, dst, kind, paths_config)
        if not os.path.exists(meta_path):
            print(f"[AVISO] tabela de cross-feed [{kind}]: {meta_path} nao existe -- par {src}->{dst} fora da tabela")
            continue
        with open(meta_path) as f:
            meta = yaml.safe_load(f) or {}
        counts = meta.get("counts") or {}
        n_truth = counts.get("mc_truth_src") or 0
        st = [k for k in counts if k not in ("input", "mc_truth_src")]
        stages += [s for s in st if s not in stages]
        rows.append({"src": src, "dst": dst, "n_input": int(counts.get("input", 0)), "n_truth": int(n_truth),
                     "n_final": int(counts[st[-1]]) if st else 0,
                     "counts": {s: int(counts[s]) for s in st},
                     "efficiency": {s: (counts[s] / n_truth if n_truth else None) for s in st},
                     "efficiency_total": (counts[st[-1]] / n_truth if (st and n_truth) else None),
                     "sample": meta.get("file"), "written": meta.get("written")})
    files = efficiency_table_files(kind, paths_config, results_root)
    os.makedirs(os.path.dirname(files["yaml"]), exist_ok=True)
    with open(files["yaml"], "w") as f:
        yaml.safe_dump({"kind": kind, "definition": "eff = N(passa ate a etapa do destino) / N(MC verdadeiro da origem)",
                        "stages": stages, "pairs": rows}, f, sort_keys=False)
    with open(files["csv"], "w") as f:
        f.write(",".join(["src", "dst", "n_truth"] + [f"eff_{s}" for s in stages] + ["n_final"]) + "\n")
        for r in rows:
            effs = [("" if r["efficiency"].get(s) is None else f"{r['efficiency'][s]:.6g}") for s in stages]
            f.write(",".join([r["src"], r["dst"], str(r["n_truth"])] + effs + [str(r["n_final"])]) + "\n")
    _plot_efficiency_table(files["pdf"], rows, stages, kind)
    try:
        mass_distributions(kind, rows, os.path.dirname(files["yaml"]))
    except Exception:
        import traceback
        print(f"[AVISO] distribuicoes de massa do cross-feed [{kind}] falharam (a tabela ja esta gravada):")
        traceback.print_exc()
    for r in rows:
        tot = r["efficiency_total"]
        print(f"  {r['src']:>6} -> {r['dst']:<6} [{kind}]: {r['n_truth']} verdadeiros -> {r['n_final']} "
              f"({'-' if tot is None else f'{100 * tot:.4f}%'})")
    print(f"[INFO] tabela de eficiencia do cross-feed [{kind}]: {files['pdf']}")
    return files


def _fmt_eff(e):
    if e is None:
        return "-"
    p = 100.0 * e
    return f"{p:.2f}%" if p >= 0.1 else (f"{p:.3f}%" if p >= 0.001 else f"{p:.1e}%")


def _plot_efficiency_table(path, rows, stages, kind):
    """Tabela (linhas = pares origem -> destino, colunas = etapas do destino), fontes grandes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    head = ["origin → destination", "N truth"] + [STAGE_LABELS.get(s, s) for s in stages] + ["N final"]
    cells = [[f"{r['src']} → {r['dst']}", f"{r['n_truth']:,}"] + [_fmt_eff(r["efficiency"].get(s)) for s in stages]
             + [f"{r['n_final']:,}"] for r in rows] or [["(nenhum par)"] + [""] * (len(head) - 1)]
    fig_w = max(18.0, 3.0 * len(head))
    fig, ax = plt.subplots(figsize=(fig_w, 1.6 + 0.9 * (len(cells) + 1)))
    ax.set_axis_off()
    tab = ax.table(cellText=cells, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(18)
    tab.scale(1.0, 2.6)
    for (i, j), cell in tab.get_celld().items():
        if i == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#dbe4f0")
        elif j == len(head) - 2:
            cell.set_text_props(weight="bold")
    tab.auto_set_column_width(list(range(len(head))))
    ax.set_title(f"Cross-feed MC efficiency after the destination-channel cuts [{kind}]\n"
                 "(cumulative, relative to the truth-matched MC of the origin)", fontsize=24, pad=20)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def mass_distributions(kind, rows, out_dir, n_bins=80):
    """Massa do B (hipotese do destino) do MC de cada ORIGEM depois de TODAS as selecoes do destino desta amostra
    (as linhas da tabela de eficiencia): crossfeed_mass_<kind>.pdf (um painel por par) e crossfeed_mass_<kind>.yaml
    (o histograma de cada par: bordas, contagens, N, media e RMS), em CROSSFEED_EFFICIENCY/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import uproot

    from .plotting import header

    m_b = 5279.34
    hists = []
    for r in rows:
        sample = r.get("sample")
        if not sample or not os.path.exists(sample):
            print(f"[AVISO] massa do cross-feed {r['src']}->{r['dst']} [{kind}]: sem a amostra {sample}")
            continue
        with uproot.open(sample) as f:
            m = f[TREE][mass_branch(r["dst"])].array(library="np").astype(float)
        m = m[np.isfinite(m)]
        if m.size:
            lo, hi = np.percentile(m, [0.5, 99.5])
            pad = 0.05 * max(hi - lo, 50.0)
            lo, hi = 10.0 * np.floor((lo - pad) / 10.0), 10.0 * np.ceil((hi + pad) / 10.0)
        else:
            lo, hi = m_b - 300.0, m_b + 300.0
        edges = np.linspace(lo, hi, n_bins + 1)
        counts, _ = np.histogram(m, edges)
        hists.append({"src": r["src"], "dst": r["dst"], "mass_branch": mass_branch(r["dst"]), "n": int(m.size),
                      "n_in_plot": int(counts.sum()), "mean_mev": float(m.mean()) if m.size else None,
                      "rms_mev": float(m.std()) if m.size else None,
                      "median_mev": float(np.median(m)) if m.size else None,
                      "bin_edges_mev": [float(x) for x in edges], "counts": [int(x) for x in counts]})

    with open(os.path.join(out_dir, f"crossfeed_mass_{kind}.yaml"), "w") as f:
        yaml.safe_dump({"kind": kind, "units": "MeV/c^2",
                        "definition": "massa do B na hipotese do destino, MC verdadeiro da origem, depois de todas "
                                      "as selecoes do destino desta amostra", "pairs": hists}, f, sort_keys=False)
    if not hists:
        return None
    ncol = min(3, len(hists))
    nrow = -(-len(hists) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(13 * ncol, 10 * nrow), squeeze=False)
    for ax, h in zip(axs.flat, hists):
        e = np.asarray(h["bin_edges_mev"])
        c = np.asarray(h["counts"])
        ax.stairs(c, e, fill=True, color="#2a78d6", alpha=0.25)
        ax.stairs(c, e, color="#0b1d51", lw=3.5)
        ax.axvline(m_b, color="#e34948", ls="--", lw=3, label=r"$m_B$")
        ax.set_xlim(e[0], e[-1])
        ax.set_ylim(0, 1.4 * max(int(c.max()) if c.size else 1, 1))
        header(ax, h["dst"], data=False, fontsize=34)
        ax.set_xlabel(chreg.get(h["dst"]).mass_label() + r" [MeV/$c^2$]", fontsize=30)
        ax.set_ylabel(f"candidates / {e[1] - e[0]:.0f} MeV", fontsize=30)
        ax.tick_params(axis="both", which="major", labelsize=24)
        ax.legend(fontsize=24, loc="upper right")
        info = [rf"{chreg.get(h['src']).name} $\to$ {chreg.get(h['dst']).name} (mis-ID)"]
        if h["n"]:
            info.append(f"N = {h['n']:,}")
        ax.text(0.04, 0.95, "\n".join(info), transform=ax.transAxes, ha="left", va="top", fontsize=24)
    for ax in list(axs.flat)[len(hists):]:
        ax.set_axis_off()
    fig.tight_layout()
    path = os.path.join(out_dir, f"crossfeed_mass_{kind}.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"[INFO] distribuicoes de massa do cross-feed [{kind}]: {path}")
    return path


def fit_settings(src, dst, cfg):
    fcfg = cfg.get("fit") or {}
    per = dict(fcfg.get("default") or {})
    per.update((fcfg.get("pairs") or {}).get(datasets.crossfeed_name(src, dst)) or {})
    return fcfg, per


def fit(src, dst, kind="study", cfg=None, paths_config=None, results_root=None, make_plot=True):
    import uproot

    cfg = cfg or load_config()
    src, dst = chreg.get(src).name, chreg.get(dst).name
    fcfg, per = fit_settings(src, dst, cfg)
    sample = datasets.crossfeed_sample_path(src, dst, kind, paths_config)
    with uproot.open(sample) as f:
        m = f[TREE][mass_branch(dst)].array(library="np").astype(float)
    if m.size and not (1000.0 < float(np.median(m)) < 20000.0):
        raise ValueError(f"{sample}: mediana de {mass_branch(dst)} = {np.median(m):.4g} -- nao parece MeV/c^2")
    lo, hi = (float(x) for x in per["range_mev"])
    in_rng = m[(m > lo) & (m < hi)]
    guess = per.get("mass_guess_mev", "auto")
    guess = float(np.median(in_rng)) if (guess == "auto" and in_rng.size) else (float(guess) if guess != "auto" else 0.5 * (lo + hi))
    out_dir = datasets.crossfeed_results_dir(dst, results_root, paths_config)
    os.makedirs(out_dir, exist_ok=True)
    res = {"source": src, "destination": dst, "kind": kind, "sample": sample, "mass_branch": mass_branch(dst),
           "model": "double_cb", "units": "MeV/c^2", "n_total": int(m.size), "n_in_range": int(in_rng.size),
           "range_mev": [lo, hi]}
    if in_rng.size < int(fcfg.get("min_events", 50)):
        res.update(status="insufficient_statistics", fitted=False)
        print(f"[AVISO] cross-feed {src}->{dst} [{kind}]: {in_rng.size} eventos no range -- sem fit")
    else:
        r = massfit.fit_double_cb(in_rng, lo, hi, guess, fcfg["bounds"], n_retries=int(fcfg.get("n_retries", 6)))
        res.update(status="ok" if r["valid"] else "fit_invalid", fitted=True, **r)
        v, e = r["values"], r["errors"]
        res["peaking_pars"] = {f"{k}_peak": v[k] for k in ("mu", "sigma1", "alpha1", "n1", "sigma2", "alpha2", "n2")}
        res["peaking_pars"]["f_peak"] = v["f"]
        res["peaking_pars_errors"] = {f"{k}_peak": e[k] for k in ("mu", "sigma1", "alpha1", "n1", "sigma2", "alpha2", "n2")}
        res["peaking_pars_errors"]["f_peak"] = e["f"]
        if make_plot:
            pars = [v[k] for k in massfit.DOUBLE_CB_PARS]
            comps = massfit.double_cb_components
            ch_dst = chreg.get(dst)
            massfit.plot_fit(
                os.path.join(out_dir, f"fit_{src}_{dst}_{kind}.pdf"), in_rng, lo, hi,
                lambda x: massfit.double_cb_pdf(x, lo, hi, *pars),
                [("CB$_1$", lambda x: comps(x, lo, hi, *pars)["CB1"]), ("CB$_2$", lambda x: comps(x, lo, hi, *pars)["CB2"])],
                title=rf"{chreg.get(src).name} $\to$ {ch_dst.name} (mis-ID)",
                xlabel=ch_dst.mass_label() + r" [MeV/$c^2$]",
                stats_lines=[rf"$\chi^2$/ndf = {r['chi2_ndf']:.2f}", f"N = {in_rng.size:,}",
                             rf"$\mu = {v['mu']:.1f} \pm {e['mu']:.1f}$ MeV/$c^2$",
                             rf"$\sigma_{{eff}} = {r['sigma_eff_mev']:.1f}$ MeV/$c^2$"],
                channel=dst)
        print(f"[INFO] cross-feed {src}->{dst} [{kind}]: mu={v['mu']:.1f} MeV sigma_eff={r['sigma_eff_mev']:.1f} MeV "
              f"chi2/ndf={r['chi2_ndf']:.2f} valid={r['valid']} no_limite={r['parameters_at_limit']}")
    path = datasets.crossfeed_fit_path(src, dst, kind, results_root, paths_config)
    with open(path, "w") as f:
        yaml.dump(res, f, default_flow_style=False, sort_keys=False)
    return path
