"""Etapas apply (score do k-fold em todo o L4) e cut (XGB_PROB > corte).

O APPLY guarda so o score e as colunas que o threshold le (massa, run, momentos); o FINAL e o L4 inteiro + essas
colunas, so os candidatos que passam o corte (o disco do servidor nao comporta mais uma copia inteira do L4)."""

import os

import numpy as np
import uproot
import yaml

from mva import plots
from mva.features import add_engineered, fold_of, iterate, required_branches


def load_models(cfg):
    with open(cfg["model_meta"]) as f:
        meta = yaml.safe_load(f)
    folder = os.path.dirname(cfg["model_meta"])
    models = []
    for name in meta["models"]:
        if meta.get("classifier", "xgboost") == "ugb":
            import joblib
            models.append(joblib.load(os.path.join(folder, name)))
        else:
            import xgboost as xgb
            m = xgb.XGBClassifier()
            m.load_model(os.path.join(folder, name))
            m.set_params(n_jobs=cfg["n_threads"])
            models.append(m)
    return meta, models


def score(meta, models, df):
    """Score de cada candidato com o modelo do fold dele (o que nao o viu no treino)."""
    folds = fold_of(df[meta["fold_branch"]].to_numpy(), meta["kfold"])
    ugb = meta.get("classifier", "xgboost") == "ugb"
    out = np.empty(len(df))
    for k, (model, nt) in enumerate(zip(models, meta["n_trees"])):
        sel = folds == k
        if sel.any():
            X = df.loc[sel, meta["features"]]
            out[sel] = (model.predict_proba(X) if ugb else model.predict_proba(X, iteration_range=(0, int(nt))))[:, 1]
    return out


def score_file(path, tree, meta, models, extra=()):
    """{score, <extra>} na ordem das linhas do arquivo."""
    branches = required_branches(meta["features"], [meta["fold_branch"]] + list(extra))
    s, ex = [], {b: [] for b in extra}
    for _, df in iterate([path], tree, branches):
        df = add_engineered(df, meta["features"])
        s.append(score(meta, models, df))
        for b in extra:
            ex[b].append(df[b].to_numpy())
    return np.concatenate(s), {b: np.concatenate(v) for b, v in ex.items()}


def write_with_columns(in_path, tree, out_path, columns, keep=None, query=None):
    """in_path (todas as colunas, ou so `keep`) + as colunas {nome: array na ordem das linhas} -> out_path; com
    `query`, so as linhas que passam. Devolve (linhas lidas, linhas gravadas)."""
    import ROOT

    from utils_selections.persist import snapshot_options, verify_root

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    friend = out_path + ".friend.root"
    cols = {f"mvaf_{k}": np.asarray(v, dtype=np.float64) for k, v in columns.items()}
    with uproot.recreate(friend) as f:   # mktree = TTree explicito (f[nome] = dict vira RNTuple no uproot novo)
        f.mktree("mvafriend", {k: np.float64 for k in cols})
        f["mvafriend"].extend(cols)
    if ROOT.IsImplicitMTEnabled():
        ROOT.DisableImplicitMT()
    f_in = ROOT.TFile.Open(in_path)
    try:
        t_in = f_in.Get(tree)
        for k, v in columns.items():
            if int(t_in.GetEntries()) != len(v):
                raise RuntimeError(f"{in_path}: {t_in.GetEntries()} entradas x {len(v)} valores de {k}")
        original = [b.GetName() for b in t_in.GetListOfBranches()]
        t_in.ResetBit(ROOT.TTree.kEntriesReshuffled)
        t_in.AddFriend("mvafriend", friend)
        rdf = ROOT.RDataFrame(t_in)
        for k in columns:
            rdf = rdf.Redefine(k, f"mvafriend.mvaf_{k}") if k in original else rdf.Define(k, f"mvafriend.mvaf_{k}")
        n0 = rdf.Count()
        if query:
            rdf = rdf.Filter(query)
        n1 = rdf.Count()
        base = original if keep is None else [c for c in keep if c in original]
        rdf.Snapshot(tree, out_path, list(dict.fromkeys(base + list(columns))), snapshot_options())
        counts = int(n0.GetValue()), int(n1.GetValue())
        del rdf
        verify_root(out_path, tree, counts[1])
    finally:
        f_in.Close()
        os.remove(friend)
    return counts


def run_apply(cfg):
    ch, branch, tree, mass = cfg["channel"], cfg["score_branch"], cfg["tree"], cfg["mass_branch"]
    from utils_selections import dalitz as dz
    meta, models = load_models(cfg)
    print(f"[APPLY {ch}] {len(models)} modelos (k-fold), branch {branch}")
    # Nos canais nao simetricos, o square Dalitz do sq_pair do dalitz.yaml (o par em que o MC foi gerado) vai junto
    # como branch: SQDP_MPRIME e SQDP_THETAPRIME (momentos dos tracos, com a massa do proprio candidato).
    dcfg = dz.load_config()
    add_sqdp = not dz.channel_layout(ch, dcfg)[0]
    collected = {}
    for kind in ("data", "mc"):
        s_all, m_all, w_all = [], [], []
        for i, (path_in, path_out) in enumerate(zip(cfg["inputs"][kind], cfg["apply"][kind])):
            s, ex = score_file(path_in, tree, meta, models, extra=[mass] + (dz.MOMENTA if add_sqdp else []))
            cols = {branch: s}
            if add_sqdp:
                v = dz.momentum_variables(ex, ch, dcfg)
                cols["SQDP_MPRIME"], cols["SQDP_THETAPRIME"] = v["SQDP_M"], v["SQDP_TH"]
            if kind == "mc" and cfg["mc_weights"]:
                with uproot.open(cfg["mc_weights"][i]) as fw:
                    tw = fw["DecayTree"]
                    for col in ("w_mc", "w_acc"):
                        if col in tw.keys():
                            cols[col] = tw[col].array(library="np").astype(float)
                w_all.append(cols["w_mc"])
            write_with_columns(path_in, tree, path_out, cols, keep=[mass, "RUNNUMBER"] + dz.MOMENTA)
            print(f"  {os.path.basename(path_in)}: {len(s)} candidatos ({', '.join(cols)}) -> {path_out}")
            s_all.append(s)
            m_all.append(ex[mass])
        collected[kind] = (np.concatenate(s_all), np.concatenate(m_all), np.concatenate(w_all) if w_all else None)
    from fits import bmass
    lo, hi = bmass.channel_setup(ch)["range"]
    s_mc, m_mc, w_mc = collected["mc"]
    sel = (m_mc > lo) & (m_mc < hi)
    try:
        plots.mva_output(plots.style(), ch, collected["data"][0], collected["data"][1], s_mc[sel],
                         float(cfg["background"].get("min_mev", 5500.0)), cfg["dirs"]["apply"])
    except Exception:
        import traceback
        print(f"[AVISO] plot MVA_OUTPUT de {ch} falhou (os arquivos com o score ja estao gravados):")
        traceback.print_exc()


def chosen_cut(cfg):
    """(corte, origem): channels.<CH>.cut do mva.yaml, ou o corte da FOM maxima do threshold."""
    if cfg["cut"] is not None:
        return cfg["cut"], "mva.yaml (channels.cut)"
    with open(cfg["threshold_yaml"]) as f:
        return float(yaml.safe_load(f)["best_cut"]), cfg["threshold_yaml"]


def run_cut(cfg):
    ch, branch, tree = cfg["channel"], cfg["score_branch"], cfg["tree"]
    cut, source = chosen_cut(cfg)
    query = f"{branch} > {cut}"
    print(f"[CUT {ch}] {query} (de {source})")
    report = {"channel": ch, "cut": cut, "query": query, "source": source, "efficiency": {}}
    for kind in ("data", "mc"):
        n0 = n1 = 0
        for path_l4, path_in, path_out in zip(cfg["inputs"][kind], cfg["apply"][kind], cfg["final"][kind]):
            with uproot.open(path_in) as f:
                t = f[tree]
                new = [c for c in (branch, "SQDP_MPRIME", "SQDP_THETAPRIME", "w_mc", "w_acc") if c in t.keys()]
                cols = {c: t[c].array(library="np") for c in new}
            a, b = write_with_columns(path_l4, tree, path_out, cols, query=query)
            print(f"  {os.path.basename(path_l4)}: {a} -> {b} ({100.0 * b / max(a, 1):.2f}%) -> {path_out}")
            n0, n1 = n0 + a, n1 + b
        report["efficiency"][kind] = {"n_before": n0, "n_after": n1, "efficiency": n1 / n0 if n0 else 0.0,
                                      "outputs": cfg["final"][kind]}
    os.makedirs(os.path.dirname(cfg["cut_report"]), exist_ok=True)
    with open(cfg["cut_report"], "w") as f:
        yaml.safe_dump(report, f, sort_keys=False)
    return report
