"""BDT: treino k-fold e aplicacao fora do fold.

mva.classifier: ugb      uGB do hep_ml (UGradientBoostingClassifier + BinFlatnessLossFunction): a perda tem um termo
                         que deixa a eficiencia do sinal plana no square Dalitz (m', theta'); cada fold treina numa
                         subamostra de ate ugb.max_per_class eventos por classe, com as duas classes de mesmo peso.
mva.classifier: xgboost  XGBoost (com ou sem parada antecipada).
Nos dois, o peso do sinal acima do quantil mva.train_weight_cap e cortado no treino.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import yaml

from . import config, features, kinematics


def fold_of(values, n_folds):
    v = np.asarray(values)
    if np.issubdtype(v.dtype, np.floating):
        v = v.astype(np.int64)
    return np.mod(v.astype(np.uint64), np.uint64(n_folds)).astype(np.int64)


def read(cfg, ch, path, names, select=None, extra=(), feats=None, event=True):
    """Variaveis do modelo (feats; padrao = mva.features) + names/extra de um arquivo, com os nomes do modelo: uma
    variavel com mva.features.<v>.branch e lida dessa branch; as outras com o mesmo nome, ou construidas (engineered)."""
    import uproot
    feats = list(feats or config.feature_names(cfg))
    fmap, cfg = config.feature_reading(cfg)
    ev = [config.branch(cfg, "event", ch.name)] if event else []
    cols = list(dict.fromkeys(features.raw_branches(cfg, feats) + list(names) + ev + list(extra)))
    src = {c: fmap.get(c, c) for c in cols}
    parts = []
    with uproot.open(path) as f:
        t = f[ch.tree]
        missing = [s if s == c else f"{s} ({c})" for c, s in src.items() if s not in t.keys()]
        if missing:
            raise KeyError(f"{path}: branches ausentes {missing}")
        offset = 0
        for arrs in t.iterate(list(dict.fromkeys(src.values())), library="np", step_size="300 MB"):
            df = pd.DataFrame({c: arrs[s] for c, s in src.items()})
            df["_entry"] = np.arange(offset, offset + len(df))
            offset += len(df)
            if select is not None:
                df = df[np.asarray(select(df), dtype=bool)]
            if len(df):
                features.add(cfg, df, feats)
                parts.append(df)
    if not parts:
        return pd.DataFrame(columns=cols + feats + ["_entry"])
    return pd.concat(parts, ignore_index=True)


def signal_weights(cfg, ch, n_per_file):
    """w_total do sPlot deste pacote, linha a linha com cada arquivo de MC."""
    import uproot
    files = config.outputs(cfg, ch.name)["splot"][len(ch.data_files):len(ch.data_files) + len(ch.mc_files)]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"treino {ch.name}: signal_weights={cfg['mva'].get('signal_weights')} precisa dos "
                                f"pesos do sPlot {missing} (ligue steps.splot ou use signal_weights: none)")
    out = []
    for path, n in zip(files, n_per_file):
        with uproot.open(path) as f:
            w = f["DecayTree"]["w_total"].array(library="np").astype(float)
        if len(w) != n:
            raise RuntimeError(f"{path}: {len(w)} pesos x {n} candidatos -- refaca o sPlot")
        out.append(w)
    return out


DALITZ_COLS = ("SQDP_M", "SQDP_TH")


def classifier(cfg):
    kind = str(cfg["mva"].get("classifier", "xgboost")).lower()
    if kind not in ("ugb", "xgboost"):
        raise ValueError(f"config.yaml: mva.classifier = {kind!r} (ugb ou xgboost)")
    return kind


def training_sample(cfg, ch):
    m = cfg["mva"]
    feats = config.feature_names(cfg)
    mass = config.branch(cfg, "mass", ch.name)
    lo, hi = config.background_range(cfg, ch)
    mom = kinematics.momentum_branches(cfg, ch.name)
    ugb = classifier(cfg) == "ugb"

    def in_sideband(df):
        x = df[mass].to_numpy(float)
        sel = (x >= lo) if hi is None else ((x >= lo) & (x <= hi))
        return sel & kinematics.reflection_keep(df, cfg, ch)

    bkg = pd.concat([read(cfg, ch, p, [mass] + mom, in_sideband) for p in ch.data_files], ignore_index=True)
    sig_parts = [read(cfg, ch, p, [mass] + (mom if ugb else [])) for p in ch.mc_files]
    mode = m.get("signal_weights", "select")
    if mode != "none":
        ws = signal_weights(cfg, ch, [int(s["_entry"].max()) + 1 if len(s) else 0 for s in sig_parts])
        for s, w in zip(sig_parts, ws):
            s["weight"] = w[s["_entry"].to_numpy()]
    sig = pd.concat(sig_parts, ignore_index=True)
    if ch.fit_range:                                         # sinal: MC no intervalo do fit de massa (como no Analysis/MVA)
        x = sig[mass].to_numpy(float)
        sig = sig[(x > ch.fit_range[0]) & (x < ch.fit_range[1])].reset_index(drop=True)
    if mode != "none":
        sig = sig[sig["weight"] > 0].reset_index(drop=True)
        if mode == "select":
            sig["weight"] = 1.0
        else:
            sig["weight"] *= len(sig) / sig["weight"].sum()
    else:
        sig["weight"] = 1.0
    bkg["weight"] = 1.0
    cap = m.get("max_background")
    if cap and len(bkg) > int(cap):
        bkg = bkg.sample(int(cap), random_state=int(cfg.get("seed", 42))).reset_index(drop=True)
    event = config.branch(cfg, "event", ch.name)
    df = pd.concat([bkg.assign(label=0), sig.assign(label=1)], ignore_index=True)
    extra = []
    if ugb:
        from . import dalitz
        dv = dalitz.variables(df, cfg, ch)
        df["SQDP_M"], df["SQDP_TH"] = dv["SQDP_MPRIME"], dv["SQDP_THETA"]
        extra = list(DALITZ_COLS)
    df = df[np.isfinite(df[feats + extra].to_numpy(dtype=float)).all(axis=1)].reset_index(drop=True)
    df["fold"] = fold_of(df[event].to_numpy(), int(m.get("n_folds", 5)))
    return df[feats + extra + ["label", "weight", "fold", mass]]


def train_weights(cfg, y, w):
    """Peso do treino: o do sinal cortado no quantil mva.train_weight_cap."""
    cap = cfg["mva"].get("train_weight_cap")
    wt = np.asarray(w, float).copy()
    if cap and (y == 1).any():
        wt[y == 1] = np.minimum(wt[y == 1], float(np.quantile(wt[y == 1], float(cap))))
    return wt


def _curves(clf, X, y, w, idx, n_max, seed):
    """logloss e AUC a cada arvore (como o evals_result do XGBoost), numa subamostra de ate n_max eventos."""
    from sklearn.metrics import log_loss, roc_auc_score
    if len(idx) > n_max:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n_max, replace=False))
    out = {"logloss": [], "auc": []}
    for p in clf.staged_predict_proba(X.iloc[idx]):
        p1 = np.clip(p[:, 1], 1e-7, 1 - 1e-7)
        out["logloss"].append(float(log_loss(y[idx], p1, sample_weight=w[idx], labels=[0, 1])))
        out["auc"].append(float(roc_auc_score(y[idx], p1, sample_weight=w[idx])))
    return out


def ugb_fold(X, y, w, wt, idx_tr, idx_te, k, feats, uc, seed):
    """Um fold do uGB: treino numa subamostra por classe, score no fold k e as curvas de aprendizado."""
    from hep_ml.gradientboosting import UGradientBoostingClassifier
    from hep_ml.losses import BinFlatnessLossFunction
    r = np.random.default_rng(seed + k)
    n_max = int(uc.get("max_per_class", 100000))
    sub = np.sort(np.concatenate([r.choice(idx_tr[y[idx_tr] == lab], min(n_max, int((y[idx_tr] == lab).sum())),
                                           replace=False) for lab in (0, 1)]))
    ws = wt[sub].copy()
    for lab in (0, 1):
        ws[y[sub] == lab] /= ws[y[sub] == lab].sum()
    ws *= len(sub) / ws.sum()
    loss = BinFlatnessLossFunction(list(DALITZ_COLS), uniform_label=1, n_bins=int(uc.get("flatness_bins", 8)),
                                   fl_coefficient=float(uc.get("flatness", 50.0)))
    clf = UGradientBoostingClassifier(loss=loss, n_estimators=int(uc.get("n_estimators", 250)),
                                      max_depth=int(uc.get("max_depth", 3)),
                                      learning_rate=float(uc.get("learning_rate", 0.1)),
                                      subsample=float(uc.get("subsample", 0.7)),
                                      min_samples_leaf=int(uc.get("min_samples_leaf", 500)),
                                      train_features=list(feats), random_state=seed)
    clf.fit(X.iloc[sub], y[sub], sample_weight=ws)
    s_te = clf.predict_proba(X.iloc[idx_te])[:, 1]
    s_fit = clf.predict_proba(X.iloc[sub])[:, 1]
    ev = {"validation_0": _curves(clf, X, y, w, sub, 100000, seed),
          "validation_1": _curves(clf, X, y, w, idx_te, 100000, seed)}
    clf.loss = None                                          # a perda guarda a amostra de treino; o score nao usa
    return clf, sub, s_fit, s_te, ev


def plateau(evals, n_fit, fraction):
    ll = np.asarray(evals["validation_1"]["logloss"][:n_fit])
    gain = ll[0] - ll
    if not fraction or gain.max() <= 0:
        return len(ll)
    return int(np.argmax(gain >= float(fraction) * gain.max())) + 1


def train(cfg, channel, make_plots=True, log=print):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    t0 = time.time()
    m = cfg["mva"]
    ch = config.Channel(channel, cfg)
    feats = config.feature_names(cfg)
    seed = int(cfg.get("seed", 42))
    model_dir = config.model_dir(cfg, ch.name)
    os.makedirs(model_dir, exist_ok=True)
    df = training_sample(cfg, ch)
    kind = classifier(cfg)
    X, y, w = df[feats].to_numpy(np.float32), df["label"].to_numpy(), df["weight"].to_numpy(float)
    wt = train_weights(cfg, y, w)
    weighted = not np.allclose(w, 1.0)
    spw = wt[y == 0].sum() / wt[y == 1].sum()
    n_folds = int(m.get("n_folds", 5))
    n_est, n_stop = int(m.get("n_estimators", 3000)), m.get("early_stopping_rounds")
    n_stop = int(n_stop) if n_stop else None
    log(f"[TRAIN {ch.name}] {kind} | fundo {int((y == 0).sum())}, sinal {int((y == 1).sum())}, {n_folds} folds")
    df["score_test"] = np.nan
    ot, evals, n_trees, n_trained, aucs = [], {}, [], [], []
    model_files = []
    if kind == "ugb":
        import joblib
        uc = dict(m.get("ugb") or {})
        Xd = df[list(feats) + list(DALITZ_COLS)]
        fold = df["fold"].to_numpy()
        splits = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_folds)]
        outs = joblib.Parallel(n_jobs=min(n_folds, int(cfg.get("n_threads", 8))), backend="loky")(
            joblib.delayed(ugb_fold)(Xd, y, w, wt, tr, te, k, feats, uc, seed) for k, (tr, te) in enumerate(splits))
        for k, ((tr, te), (clf, sub, s_fit, s_te, ev)) in enumerate(zip(splits, outs)):
            name = f"model_fold{k}.pkl"
            joblib.dump(clf, os.path.join(model_dir, name))
            model_files.append(name)
            nt = int(uc.get("n_estimators", 250))
            df.loc[te, "score_test"] = s_te
            ot.append(pd.DataFrame({"score": s_fit, "label": y[sub], "set": "train"}))
            ot.append(pd.DataFrame({"score": s_te, "label": y[te], "set": "test"}))
            evals[f"fold{k}"] = {"n_trees": nt, "n_trained": nt, "result": ev}
            n_trees.append(nt)
            n_trained.append(nt)
            aucs.append(float(roc_auc_score(y[te], s_te)))
            log(f"[TRAIN {ch.name}] fold {k}: uGB {nt} arvores, {len(sub)} eventos, AUC teste {aucs[-1]:.4f}")
    for k in (range(n_folds) if kind == "xgboost" else []):
        import xgboost as xgb
        idx_tr, idx_te = np.flatnonzero(df["fold"].to_numpy() != k), np.flatnonzero(df["fold"].to_numpy() == k)
        if n_stop:
            idx_fit, idx_val = train_test_split(idx_tr, test_size=float(m.get("validation_fraction", 0.2)),
                                                stratify=y[idx_tr], random_state=seed + k)
        else:
            idx_fit, idx_val = idx_tr, idx_te
        sub = np.random.default_rng(seed + k).choice(idx_fit, min(int(m.get("n_train_monitor", 100000)), len(idx_fit)),
                                                     replace=False)
        clf = xgb.XGBClassifier(**m["params"], n_estimators=n_est, early_stopping_rounds=n_stop,
                                eval_metric=["auc", "logloss"], objective="binary:logistic", scale_pos_weight=spw,
                                tree_method="hist", n_jobs=int(cfg.get("n_threads", 8)), random_state=seed)
        clf.fit(X[idx_fit], y[idx_fit], sample_weight=wt[idx_fit] if weighted else None,
                eval_set=[(X[sub], y[sub]), (X[idx_val], y[idx_val])],
                sample_weight_eval_set=[w[sub], w[idx_val]] if weighted else None, verbose=False)
        ev = clf.evals_result()
        n_fit = int(clf.best_iteration) + 1 if n_stop else n_est
        n_use = plateau(ev, n_fit, m.get("plateau_fraction"))
        clf.get_booster().set_attr(best_iteration=str(n_use - 1))
        clf.save_model(os.path.join(model_dir, f"model_fold{k}.json"))
        model_files.append(f"model_fold{k}.json")
        it = (0, n_use)
        s_te = clf.predict_proba(X[idx_te], iteration_range=it)[:, 1]
        df.loc[idx_te, "score_test"] = s_te
        ot.append(pd.DataFrame({"score": clf.predict_proba(X[sub], iteration_range=it)[:, 1], "label": y[sub], "set": "train"}))
        ot.append(pd.DataFrame({"score": s_te, "label": y[idx_te], "set": "test"}))
        evals[f"fold{k}"] = {"n_trees": n_use, "n_trained": n_fit, "result": ev}
        n_trees.append(n_use)
        n_trained.append(n_fit)
        aucs.append(float(roc_auc_score(y[idx_te], s_te)))
        log(f"[TRAIN {ch.name}] fold {k}: {n_use} de {n_fit} arvores, AUC teste {aucs[-1]:.4f}")
    df.to_parquet(os.path.join(model_dir, "training_sample.parquet"), index=False)
    pd.concat(ot, ignore_index=True).to_parquet(os.path.join(model_dir, "overtraining_scores.parquet"), index=False)
    with open(os.path.join(model_dir, "evals_result.json"), "w") as f:
        json.dump(evals, f)
    meta = {"channel": ch.name, "features": list(feats), "n_folds": n_folds, "classifier": kind,
            "fold_branch": config.branch(cfg, "event", ch.name),
            "models": model_files, "n_trees_per_model": n_trees,
            "n_trained_per_model": n_trained, "auc_test_per_model": aucs,
            "auc_test_all": float(roc_auc_score(y, df["score_test"])),
            "params": dict(m.get("ugb") or {}) if kind == "ugb" else dict(m["params"]),
            "train_weight_cap": m.get("train_weight_cap"),
            "plateau_fraction": m.get("plateau_fraction"), "signal_weights": m.get("signal_weights", "select"),
            "n_signal": int((y == 1).sum()), "n_background": int((y == 0).sum()), "scale_pos_weight": float(spw),
            "engineered": {n: (cfg.get("engineered") or {})[n] for n in feats if n in (cfg.get("engineered") or {})},
            "versions": versions()}
    with open(config.outputs(cfg, ch.name)["train"][0], "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    if make_plots:
        from . import plots
        plots.training(cfg, ch, df, pd.concat(ot, ignore_index=True), evals, model_dir)
    log(f"[TRAIN {ch.name}] AUC teste {meta['auc_test_all']:.4f} | {time.time() - t0:.0f} s")
    return meta


def versions():
    """Versoes das bibliotecas do treino (um .pkl do uGB so abre com o mesmo scikit-learn/hep_ml)."""
    import importlib
    import platform
    out = {"python": platform.python_version()}
    for mod in ("numpy", "sklearn", "hep_ml", "xgboost", "joblib"):
        try:
            out[mod] = str(importlib.import_module(mod).__version__)
        except Exception:
            pass
    return out


def load_models(cfg, ch):
    """Modelos do k-fold deste pacote ou do Analysis/MVA (model_meta.yaml dele: kfold, n_trees, classifier)."""
    mdir = config.model_dir(cfg, ch.name)
    with open(os.path.join(mdir, "model_meta.yaml")) as f:
        meta = yaml.safe_load(f)
    kf = meta.get("kfold")
    if isinstance(kf, dict):
        if kf.get("enabled", True):
            meta = dict(meta, n_folds=int(kf["n_folds"]), fold_branch=kf["fold_branch"])
        else:
            fm = meta["final_model"]
            meta = dict(meta, n_folds=1, fold_branch=None, models=[fm["file"]], n_trees_per_model=[fm.get("n_trees")])
    elif kf is not None:
        meta = dict(meta, n_folds=int(kf), n_trees_per_model=meta.get("n_trees_per_model") or meta.get("n_trees"))
    models = []
    for name in meta["models"]:
        if meta.get("classifier", "xgboost") == "ugb":
            import joblib
            models.append(joblib.load(os.path.join(mdir, name)))
        else:
            import xgboost as xgb
            clf = xgb.XGBClassifier()
            clf.load_model(os.path.join(mdir, name))
            clf.set_params(n_jobs=int(cfg.get("n_threads", 8)))
            models.append(clf)
    return meta, models


def _proba(clf, X, n_trees, ugb=False):
    if ugb:
        return clf.predict_proba(X)[:, 1]
    if n_trees:
        return clf.predict_proba(X, iteration_range=(0, int(n_trees)))[:, 1]
    return clf.predict_proba(X)[:, 1]


def predict(meta, models, df, fold_mode="event"):
    """Score de cada candidato: fold_mode event = o modelo do fold dele (o que nao o viu no treino); mean = a media dos
    k modelos (para ntuplas sem o numero do evento, com candidatos que nao entraram no treino)."""
    ugb = meta.get("classifier", "xgboost") == "ugb"
    X = df[meta["features"]] if ugb else df[meta["features"]].to_numpy(np.float32)
    trees = meta.get("n_trees_per_model") or [None] * len(models)
    if fold_mode == "mean":
        return np.mean([_proba(clf, X, n, ugb) for clf, n in zip(models, trees)], axis=0)
    if len(models) == 1 or not meta.get("fold_branch"):
        return _proba(models[0], X, trees[0], ugb)
    folds = fold_of(df[meta["fold_branch"]].to_numpy(), meta["n_folds"])
    out = np.full(len(df), np.nan)
    for k, (clf, n) in enumerate(zip(models, trees)):
        sel = folds == k
        if sel.any():
            out[sel] = _proba(clf, X[sel], n, ugb)
    return out


def apply(cfg, channel, log=print):
    from .splot import write_root
    ch = config.Channel(channel, cfg)
    meta, models = load_models(cfg, ch)
    mine, saved = cfg.get("engineered") or {}, meta.get("engineered") or {}
    clash = [n for n in meta["features"] if n in mine and n in saved and mine[n].get("kind") != saved[n].get("kind")]
    if clash:
        raise ValueError(f"{ch.name}: variaveis construidas {clash} com definicao diferente da do modelo")
    cfg_m = dict(cfg, engineered={**saved, **mine})
    fold_mode = str(cfg["mva"].get("fold_mode", "event")).lower()
    if fold_mode not in ("event", "mean"):
        raise ValueError(f"mva.fold_mode = {fold_mode!r} (event ou mean)")
    if meta.get("fold_branch") and fold_mode == "event":
        meta = dict(meta, fold_branch=config.branch(cfg, "event", ch.name))
    else:
        meta = dict(meta, fold_branch=None)
    branch = cfg["mva"].get("score_branch", "XGB_PROB")
    outs = config.outputs(cfg, ch.name)["apply"]
    log(f"[APPLY {ch.name}] modelo {config.model_dir(cfg, ch.name)}: {len(models)} modelo(s), variaveis {meta['features']}")
    now = versions()
    diff = {k: (v, now.get(k)) for k, v in (meta.get("versions") or {}).items() if k != "python" and now.get(k) != v}
    if diff:
        log(f"[APPLY {ch.name}] AVISO: versoes diferentes das do treino {{biblioteca: (treino, agora)}}: {diff}")
    for path, out in zip(ch.data_files + ch.mc_files, outs):
        df = read(cfg_m, ch, path, [], feats=meta["features"], event=fold_mode == "event")
        score = predict(meta, models, df, fold_mode)
        write_root(out, {branch: score.astype(np.float64)})
        log(f"[APPLY {ch.name}] {os.path.basename(path)}: {len(df)} -> {out}")
    return outs


def read_scores(cfg, ch, kind):
    import uproot
    branch = cfg["mva"].get("score_branch", "XGB_PROB")
    files = ch.data_files if kind == "data" else ch.mc_files
    outs = config.outputs(cfg, ch.name)["apply"]
    outs = outs[:len(ch.data_files)] if kind == "data" else outs[len(ch.data_files):]
    res = []
    for path, out in zip(files, outs):
        with uproot.open(out) as f:
            res.append(f["DecayTree"][branch].array(library="np"))
    return res
