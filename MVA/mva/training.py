"""Etapa train: amostra (MC de sinal x sideband alta do dado), k-fold pelo EVENTNUMBER e os plots do treino.

classifier: ugb      uGB do hep_ml (UGradientBoostingClassifier + BinFlatnessLossFunction): a perda tem um termo que
                     deixa a eficiencia do sinal plana no square Dalitz (m', theta'); cada fold treina numa subamostra
                     de ate ugb.max_per_class eventos por classe, com as duas classes de mesmo peso total.
classifier: xgboost  XGBoost (bloco xgboost do mva.yaml).
Nos dois, o w_mc acima do quantil train_weight_cap e cortado no treino; as metricas usam o peso inteiro.

Early stopping (ugb.early_stopping): validation_fraction do treino de cada fold fica de fora (nunca o fold de teste);
o uGB treina n_estimators arvores; se a log loss dessa validacao ainda cai (sem plato: as ultimas `rounds` arvores
baixaram mais que tol), treina de novo com o dobro, ate max_estimators; fica o numero de arvores do minimo.
As curvas de aprendizado usam pesos com as duas classes de mesma soma, para treino e teste serem comparaveis.
SHAP: uma amostra do teste (cada evento com o modelo do fold que nao o viu), na resposta crua do BDT; no uGB o SHAP e
o TreeSHAP exato (coberturas dos nos), conferido com o decision_function.
"""

import os
from math import factorial

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from mva import config, plots
from mva.features import fold_of, load

DALITZ_COLS = ("SQDP_M", "SQDP_TH")


def build_sample(cfg):
    from fits import bmass
    from utils_selections import reflections

    ch, feats, mass, tree = cfg["channel"], cfg["features"], cfg["mass_branch"], cfg["tree"]
    lo, hi = bmass.channel_setup(ch)["range"]
    bmin = float(cfg["background"].get("min_mev", 5500.0))
    veto = cfg["background"].get("reflection_veto_mev")
    dalitz = cfg["classifier"] == "ugb"
    mom = [f"p{i}_P{c}" for i in (1, 2, 3) for c in "XYZ"]          # so o Dalitz (ugb) usa os momentos
    refl = reflections.mass_columns(ch) if veto else []              # massas NATIVAS das reflexoes (3 corpos)

    def bkg_keep(df):
        keep = df[mass].to_numpy() > bmin
        return keep & reflections.keep_mask(df, ch, veto) if veto else keep

    bkg = load(cfg["inputs"]["data"], tree, feats, extra=[mass, "EVENTNUMBER"] + refl + (mom if dalitz else []),
               keep=bkg_keep)
    bkg["weight"] = 1.0
    sig = load(cfg["inputs"]["mc"], tree, feats, extra=[mass, "EVENTNUMBER"] + (mom if dalitz else []))
    w = config.read_mc_weights(cfg, len(sig))
    sig["weight"] = 1.0 if w is None else w
    keep = ((sig[mass] > lo) & (sig[mass] < hi)).to_numpy()
    if w is not None:
        keep &= w > 0
    sig = sig[keep].reset_index(drop=True)
    sig["weight"] *= len(sig) / sig["weight"].sum()
    if dalitz:
        from utils_selections import dalitz as dz
        dcfg = dz.load_config()
        for d in (sig, bkg):
            dp = dz.momentum_variables(d, ch, dcfg)
            for c in DALITZ_COLS:
                d[c] = np.asarray(dp[c], float)
    bkg["label"], sig["label"] = 0, 1
    df = pd.concat([sig, bkg], ignore_index=True)
    cols = list(feats) + (list(DALITZ_COLS) if dalitz else [])
    df = df[np.isfinite(df[cols].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    df["fold"] = fold_of(df["EVENTNUMBER"].to_numpy(), cfg["kfold"])
    ws = df.loc[df.label == 1, "weight"].to_numpy()
    print(f"[TRAIN {ch}] sinal: {len(ws)} (MC em {lo:.0f}-{hi:.0f} MeV, peso: "
          f"{'w_mc do sPlot, n_eff = %.0f' % (ws.sum() ** 2 / (ws ** 2).sum()) if w is not None else 'nenhum'}) | "
          f"fundo: {int((df.label == 0).sum())} (dado com m > {bmin:.0f} MeV"
          + (f", sem reflexoes a {veto:g} MeV" if veto else "") + ")")
    return df


def train_weights(cfg, y, w):
    """Peso do treino: o w_mc do sinal cortado no quantil train_weight_cap."""
    cap = cfg.get("train_weight_cap")
    wt = np.asarray(w, float).copy()
    if cap and (y == 1).any():
        wt[y == 1] = np.minimum(wt[y == 1], float(np.quantile(wt[y == 1], float(cap))))
    return wt


N_CURVE = 60000                       # eventos em cada curva de aprendizado (treino, validacao, teste)


def balanced(y, w):
    """Pesos com as duas classes de mesma soma (como na perda do uGB). Sem isso, a mistura sinal/fundo de cada amostra
    muda o nivel da log loss e a diferenca treino x teste nao mede overtraining."""
    wb = np.asarray(w, float).copy()
    for lab in (0, 1):
        s = wb[y == lab].sum()
        if s > 0:
            wb[y == lab] *= 0.5 * len(wb) / s
    return wb


def _curves(clf, X, y, w, idx, n_max, seed, auc=True):
    """log loss e AUC a cada arvore (pesos balanceados), numa subamostra de ate n_max eventos."""
    if len(idx) > n_max:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n_max, replace=False))
    yy, wb = y[idx], balanced(y[idx], w[idx])
    out = {"logloss": [], "auc": []}
    for p in clf.staged_predict_proba(X.iloc[idx]):
        p1 = np.clip(p[:, 1], 1e-7, 1 - 1e-7)
        out["logloss"].append(float(log_loss(yy, p1, sample_weight=wb, labels=[0, 1])))
        if auc:
            out["auc"].append(float(roc_auc_score(yy, p1, sample_weight=wb)))
    return out


def early_stop(loss, rounds, tol=0.0):
    """(numero de arvores, achou o plato): na primeira arvore em que as ultimas `rounds` nao baixaram a log loss da
    validacao mais que tol abaixo do melhor valor anterior, para e fica com o minimo ate ali; sem plato, todas."""
    loss = np.asarray(loss, float)
    for i in range(rounds, len(loss)):
        if loss[i - rounds + 1:i + 1].min() > loss[:i - rounds + 1].min() - tol:
            return int(np.argmin(loss[:i + 1])) + 1, True
    return len(loss), False


def ugb_fold(X, y, w, wt, idx_tr, idx_te, k, feats, uc, val_frac, seed):
    """Um fold do uGB: treino numa subamostra por classe, early stopping na validacao (parte do treino, nunca o fold
    de teste), score no fold k e as curvas de aprendizado (de todas as arvores treinadas)."""
    from hep_ml.gradientboosting import UGradientBoostingClassifier
    from hep_ml.losses import BinFlatnessLossFunction
    r = np.random.default_rng(seed + k)
    es = uc.get("early_stopping") or {}
    idx_fit, idx_val = idx_tr, None
    if es:
        idx_fit, idx_val = train_test_split(idx_tr, test_size=val_frac, stratify=y[idx_tr], random_state=seed + k)
        idx_fit, idx_val = np.sort(idx_fit), np.sort(idx_val)
    n_max = int(uc.get("max_per_class", 100000))
    sub = np.sort(np.concatenate([r.choice(idx_fit[y[idx_fit] == lab], min(n_max, int((y[idx_fit] == lab).sum())),
                                           replace=False) for lab in (0, 1)]))
    ws = wt[sub].copy()
    for lab in (0, 1):
        ws[y[sub] == lab] /= ws[y[sub] == lab].sum()
    ws *= len(sub) / ws.sum()
    n_trees = int(uc.get("n_estimators", 250))
    n_cap = max(n_trees, int(uc.get("max_estimators", n_trees)))
    rounds, tol = int(es.get("rounds", 30)), float(es.get("tol", 0.0))
    while True:
        loss = BinFlatnessLossFunction(list(DALITZ_COLS), uniform_label=1, n_bins=int(uc.get("flatness_bins", 8)),
                                       fl_coefficient=float(uc.get("flatness", 50.0)))
        clf = UGradientBoostingClassifier(loss=loss, n_estimators=n_trees, max_depth=int(uc.get("max_depth", 3)),
                                          learning_rate=float(uc.get("learning_rate", 0.1)),
                                          subsample=float(uc.get("subsample", 0.7)),
                                          min_samples_leaf=int(uc.get("min_samples_leaf", 500)),
                                          train_features=list(feats), random_state=seed)
        clf.fit(X.iloc[sub], y[sub], sample_weight=ws)
        if not es:
            break
        val = _curves(clf, X, y, w, idx_val, N_CURVE, seed, auc=False)["logloss"]
        n_best, plateau = early_stop(val, rounds, tol)
        if plateau or n_trees >= n_cap:
            break
        print(f"[TRAIN] fold {k + 1}: log loss da validacao ainda caindo em {n_trees} arvores -> "
              f"treina de novo com {min(2 * n_trees, n_cap)}")
        n_trees = min(2 * n_trees, n_cap)
    evals = {"validation_0": _curves(clf, X, y, w, sub, N_CURVE, seed),
             "validation_1": _curves(clf, X, y, w, idx_te, N_CURVE, seed)}
    n_best = len(clf.estimators)
    if es:
        n_best, plateau = early_stop(val, rounds, tol)
        evals["validation"] = {"logloss": val}
        evals["plateau"] = plateau
        clf.estimators = clf.estimators[:n_best]
        clf.n_estimators = n_best
        if hasattr(clf, "scores"):
            clf.scores = clf.scores[:n_best]
    evals["best_iteration"] = n_best
    s_te = clf.predict_proba(X.iloc[idx_te])[:, 1]
    s_fit = clf.predict_proba(X.iloc[sub])[:, 1]
    clf.loss = None                                          # a perda guarda a amostra de treino; o score nao usa
    return clf, sub, s_fit, s_te, evals


# ------------------------------------------------------------------------------------------------------- SHAP

def ugb_shap(clf, X):
    """TreeSHAP exato (path-dependent: as coberturas dos nos fazem a media sobre as variaveis fora do subconjunto) do
    uGB do hep_ml, na resposta crua (decision_function). Arvore a arvore, o valor de Shapley e somado sobre os
    subconjuntos das variaveis que a arvore usa (as outras tem SHAP zero nela).
    Retorna (phi [N, n_variaveis na ordem de train_features], base [N]): phi.sum(1) + base = decision_function(X)."""
    Xf = np.asarray(X[list(clf.train_features)], dtype=np.float32)
    n, m = Xf.shape
    phi = np.zeros((n, m))
    base = float(getattr(clf, "initial_step", 0.0))
    lr = float(clf.learning_rate)
    wts = {}
    for tree, leaf_values in clf.estimators:
        t = tree.tree_
        left, right, feat, thr, cov = t.children_left, t.children_right, t.feature, t.threshold, t.weighted_n_node_samples
        used = sorted({int(f) for f in feat[left >= 0]})
        kk = len(used)
        col = {f: j for j, f in enumerate(used)}
        masks = np.arange(2 ** kk)
        bits = ((masks[:, None] >> np.arange(kk)[None, :]) & 1).astype(bool)
        v = np.zeros((2 ** kk, n))
        stack = [(0, ())]
        while stack:
            node, path = stack.pop()
            if left[node] < 0:
                prod = np.ones((2 ** kk, n))
                for j, ind, frac in path:
                    prod *= np.where(bits[:, j:j + 1], ind[None, :], frac)
                v += lr * float(leaf_values[node]) * prod
                continue
            f = int(feat[node])
            go_left = Xf[:, f] <= thr[node]
            stack.append((int(left[node]), path + ((col[f], go_left, cov[left[node]] / cov[node]),)))
            stack.append((int(right[node]), path + ((col[f], ~go_left, cov[right[node]] / cov[node]),)))
        base += float(v[0, 0])
        if kk == 0:
            continue
        if kk not in wts:
            wts[kk] = np.array([factorial(s) * factorial(kk - s - 1) / factorial(kk) for s in range(kk)])
        size = bits.sum(axis=1)
        for j, f in enumerate(used):
            without = masks[~bits[:, j]]
            phi[:, f] += wts[kk][size[without]] @ (v[without | (1 << j)] - v[without])
    return phi, np.full(n, base)


def xgb_shap(model, X, n_trees):
    """SHAP do XGBoost (pred_contribs do proprio XGBoost), na resposta crua (log-odds)."""
    import xgboost as xgb
    c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, int(n_trees)))
    return c[:, :-1], c[:, -1]


def shap_values(cfg, df, models, n_trees, seed):
    """SHAP numa amostra do teste: ate shap.n_per_class eventos por classe, cada um com o modelo do fold que nao o viu;
    o sinal e sorteado com probabilidade ~ w_mc (o MC corrigido). None se shap.n_per_class = 0."""
    n_pc = int((cfg.get("shap") or {}).get("n_per_class", 2000))
    if n_pc <= 0:
        return None
    feats = list(cfg["features"])
    y, w, folds = df["label"].to_numpy(), df["weight"].to_numpy(float), df["fold"].to_numpy()
    rng = np.random.default_rng(seed)
    pick = []
    for lab in (0, 1):
        idx = np.flatnonzero((y == lab) & (w > 0))
        pick.append(rng.choice(idx, min(n_pc, len(idx)), replace=False, p=w[idx] / w[idx].sum()))
    pick = np.sort(np.concatenate(pick))
    X = df.iloc[pick][feats]
    phi, base = np.zeros((len(pick), len(feats))), np.zeros(len(pick))
    dev = 0.0
    for k, model in enumerate(models):
        sel = folds[pick] == k
        if not sel.any():
            continue
        if cfg["classifier"] == "ugb":
            phi[sel], base[sel] = ugb_shap(model, X[sel])
            dev = max(dev, float(np.max(np.abs(phi[sel].sum(1) + base[sel] - model.decision_function(X[sel])))))
        else:
            phi[sel], base[sel] = xgb_shap(model, X[sel], n_trees[k])
    if dev > 1e-4:
        print(f"[AVISO] SHAP de {cfg['channel']}: soma dos SHAP difere do score cru em ate {dev:.2g}")
    return {"phi": phi, "X": X.to_numpy(float), "y": y[pick], "base": base, "max_dev": dev}


def run_training(cfg):
    ch, feats, k_folds = cfg["channel"], cfg["features"], cfg["kfold"]
    seed = 42
    os.makedirs(cfg["dirs"]["models"], exist_ok=True)

    df = build_sample(cfg)
    y, folds, w = df["label"].to_numpy(), df["fold"].to_numpy(), df["weight"].to_numpy(float)
    wt = train_weights(cfg, y, w)
    df["score_test"] = np.nan
    ot, evals, n_trees, aucs, files, importances, models = [], [], [], [], [], [], []
    splits = [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(k_folds)]

    if cfg["classifier"] == "ugb":
        import warnings
        import joblib
        uc = cfg["ugb"]
        X = df[list(feats) + list(DALITZ_COLS)]
        outs = joblib.Parallel(n_jobs=min(k_folds, int(cfg["n_threads"])), backend="loky")(
            joblib.delayed(ugb_fold)(X, y, w, wt, tr, te, k, feats, uc, cfg["validation_fraction"], seed)
            for k, (tr, te) in enumerate(splits))
        for k, ((tr, te), (clf, fit, s_fit, s_te, ev)) in enumerate(zip(splits, outs)):
            name = f"fold{k}.pkl"
            joblib.dump(clf, os.path.join(cfg["dirs"]["models"], name))
            files.append(name)
            models.append(clf)
            n_trees.append(int(ev["best_iteration"]))
            evals.append(ev)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                importances.append(list(np.asarray(clf.feature_importances_, float)))
            df.loc[te, "score_test"] = s_te
            ot += [pd.DataFrame({"score": s_fit, "label": y[fit], "weight": w[fit], "set": "train"}),
                   pd.DataFrame({"score": s_te, "label": y[te], "weight": w[te], "set": "test"})]
            aucs.append(float(roc_auc_score(y[te], s_te, sample_weight=w[te])))
            n_all = len(ev["validation_1"]["logloss"])
            stop = (f"early stopping em {n_trees[-1]} de {n_all}"
                    + ("" if ev.get("plateau") else " (SEM plato: chegou no max_estimators)")
                    if "validation" in ev else f"{n_all}")
            print(f"[TRAIN {ch}] fold {k + 1}/{k_folds}: uGB {stop} arvores, {len(fit)} eventos | "
                  f"AUC teste {aucs[-1]:.4f}")
    else:
        import xgboost as xgb
        xc = dict(cfg["xgboost"])
        n_est, n_stop = int(xc.pop("n_estimators", 3000)), xc.pop("early_stopping_rounds", 50)
        n_stop = int(n_stop) if n_stop else None
        X = df[feats]
        spw = float(wt[y == 0].sum() / max(wt[y == 1].sum(), 1e-9))
        for k, (idx_tr, idx_te) in enumerate(splits):
            if n_stop:
                idx_fit, idx_val = train_test_split(idx_tr, test_size=cfg["validation_fraction"], stratify=y[idx_tr],
                                                    random_state=seed + k)
            else:
                idx_fit, idx_val = idx_tr, idx_te
            model = xgb.XGBClassifier(**xc, n_estimators=n_est, early_stopping_rounds=n_stop,
                                      eval_metric=["auc", "logloss"], objective="binary:logistic",
                                      scale_pos_weight=spw, n_jobs=cfg["n_threads"], random_state=seed)
            model.fit(X.iloc[idx_fit], y[idx_fit], sample_weight=wt[idx_fit],
                      eval_set=[(X.iloc[idx_fit], y[idx_fit]), (X.iloc[idx_val], y[idx_val])],
                      sample_weight_eval_set=[w[idx_fit], w[idx_val]], verbose=False)
            nt = int(model.best_iteration) + 1 if n_stop else n_est
            it = (0, nt)
            s_te = model.predict_proba(X.iloc[idx_te], iteration_range=it)[:, 1]
            s_fit = model.predict_proba(X.iloc[idx_fit], iteration_range=it)[:, 1]
            df.loc[idx_te, "score_test"] = s_te
            ot += [pd.DataFrame({"score": s_fit, "label": y[idx_fit], "weight": w[idx_fit], "set": "train"}),
                   pd.DataFrame({"score": s_te, "label": y[idx_te], "weight": w[idx_te], "set": "test"})]
            name = f"fold{k}.json"
            model.save_model(os.path.join(cfg["dirs"]["models"], name))
            files.append(name)
            models.append(model)
            n_trees.append(nt)
            aucs.append(float(roc_auc_score(y[idx_te], s_te, sample_weight=w[idx_te])))
            evals.append(dict(model.evals_result(), best_iteration=nt))
            gain = model.get_booster().get_score(importance_type="gain")
            importances.append([gain.get(f, 0.0) for f in feats])
            print(f"[TRAIN {ch}] fold {k + 1}/{k_folds}: {nt} arvores | AUC teste {aucs[-1]:.4f}")

    auc_all = float(roc_auc_score(y, df["score_test"], sample_weight=w))
    ot = pd.concat(ot, ignore_index=True)
    out = cfg["dirs"]["train"]
    st = plots.style()
    ks, extra = {}, {}

    def run(name, fn, *args):
        """Um plot que falha nao derruba o treino (os modelos ja estao salvos)."""
        try:
            return fn(*args)
        except Exception:
            import traceback
            print(f"[AVISO] plot {name} de {ch} falhou (o resto segue):")
            traceback.print_exc()
            return None

    ks = run("overtraining", plots.overtraining, st, ch, ot, out) or {}
    extra["roc"] = run("roc", plots.roc, st, ch, df, ot, out)
    ugb = cfg["classifier"] == "ugb"
    es = cfg["ugb"].get("early_stopping") if ugb else cfg["xgboost"].get("early_stopping_rounds")
    for metric in ("logloss", "auc"):
        run(f"learning {metric}", plots.learning, st, ch, evals, metric, out, "Test" if ugb else "Validation", bool(es))
    extra["importance_gain"] = run("importance", plots.importance, st, ch, importances, feats, cfg, out)
    run("correlation", plots.correlation, st, ch, df, feats, cfg, out)
    run("features", plots.features, st, ch, df, feats, cfg, out)
    extra["mass_correlation"] = run("mass correlation", plots.mass_correlation, st, ch, df, feats, cfg, out,
                                    cfg["mass_branch"])
    sh = shap_values(cfg, df, models, n_trees, seed)
    if sh is not None:
        plots.shap_summary(st, ch, sh, feats, cfg, out)
        extra["shap"] = plots.shap_importance(st, ch, sh, feats, cfg, out)
    meta = {"channel": ch, "features": list(feats), "kfold": k_folds, "fold_branch": "EVENTNUMBER",
            "classifier": cfg["classifier"], "models": files, "n_trees": n_trees,
            "n_trees_max": [len(e["validation_1"]["logloss"]) for e in evals] if ugb else None,
            "plateau": [bool(e.get("plateau")) for e in evals] if ugb else None,
            "early_stopping": es, "auc_test_per_fold": aucs,
            "auc_test": auc_all, "n_signal": int((y == 1).sum()), "n_background": int((y == 0).sum()),
            "signal_weights": cfg["signal_weights"], "mc_weights_files": cfg["mc_weights"],
            "train_weight_cap": cfg.get("train_weight_cap"),
            "signal_n_eff": float(w[y == 1].sum() ** 2 / (w[y == 1] ** 2).sum()),
            "ugb": cfg["ugb"] if cfg["classifier"] == "ugb" else None,
            "xgboost": cfg["xgboost"] if cfg["classifier"] == "xgboost" else None,
            "background": cfg["background"], "overtraining_ks": ks,
            "roc": extra.get("roc"), "importance_gain": extra.get("importance_gain"),
            "shap_mean_abs": extra.get("shap"), "mass_correlation": extra.get("mass_correlation"),
            "inputs": cfg["inputs"]}
    with open(cfg["model_meta"], "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    print(f"[TRAIN {ch}] AUC teste (todos os folds) = {auc_all:.4f} | KS {ks} | {cfg['dirs']['models']}")
    return meta
