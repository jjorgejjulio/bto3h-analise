"""Correcao do MC de sinal com o dado sWeighted como alvo (bloco splot.reweighter do config.yaml).

  nlt_weights   razao dado(sWeights) / MC em nLongTracks, em bins de quantis do dado
  reweight      hep_ml.GBReweighter em k folds: cada candidato do MC recebe o peso de um fold que nao o viu, com o log
                do multiplicador limitado ao intervalo do treino do fold; o resto do MC (fora da subamostra de treino)
                recebe a media dos folds. Teto no multiplicador, soma dos pesos preservada.
  closure_auc   AUC (e ROC) de um classificador dado x MC fora do fold: 0.5 = MC e dado indistinguiveis.
"""

import sys
import time

import numpy as np

n_eff = lambda w: float(np.sum(w) ** 2 / np.sum(np.square(w))) if np.sum(np.square(w)) > 0 else 0.0


def nlt_weights(nlt_data, w_data, nlt_mc, n_bins):
    """(peso de cada candidato do MC, bordas, razao por bin)."""
    nlt_data, nlt_mc = np.asarray(nlt_data, float), np.asarray(nlt_mc, float)
    edges = np.unique(np.quantile(nlt_data, np.linspace(0, 1, int(n_bins) + 1))).astype(float)
    edges[0], edges[-1] = min(nlt_data.min(), nlt_mc.min()), max(nlt_data.max(), nlt_mc.max()) + 1
    h_d = np.histogram(nlt_data, edges, weights=w_data)[0]
    h_m = np.histogram(nlt_mc, edges)[0].astype(float)
    ratio = np.clip(np.where(h_m > 0, (h_d / h_d.sum()) / np.where(h_m > 0, h_m / h_m.sum(), 1.0), 1.0), 0, None)
    return ratio[np.clip(np.digitize(nlt_mc, edges) - 1, 0, len(ratio) - 1)], edges, ratio


def _fit_one(params, Xm, wm, Xd, wd):
    from hep_ml.reweight import GBReweighter
    rw = GBReweighter(**params)
    rw.fit(Xm, Xd, original_weight=wm, target_weight=wd)
    f = rw.gb.decision_function(Xm)
    return rw, float(f.min()), float(f.max())


def _predict(model, X, w):
    rw, lo, hi = model
    return np.exp(np.clip(rw.gb.decision_function(X), lo, hi)) * w


def reweight(params, Xm, wm, Xd, wd, n_folds=3, n_max=200_000, w_max=5.0, threads=4, seed=42, log=print):
    """-> pesos do MC (wm x multiplicador, multiplicador <= w_max, soma = soma de wm)."""
    from joblib import Parallel, delayed

    try:
        import hep_ml.reweight  # noqa: F401
    except ImportError as e:
        raise ImportError(f"falta o hep_ml no python {sys.executable}: {sys.executable} -m pip install hep_ml") from e

    t0 = time.time()
    Xm, Xd = np.asarray(Xm, float), np.asarray(Xd, float)
    wm, wd = np.asarray(wm, float), np.asarray(wd, float)
    rng = np.random.default_rng(seed)
    im = np.sort(rng.choice(len(Xm), n_max, replace=False)) if len(Xm) > n_max else np.arange(len(Xm))
    idd = np.sort(rng.choice(len(Xd), n_max, replace=False)) if len(Xd) > n_max else np.arange(len(Xd))
    fm, fd = rng.integers(0, n_folds, len(im)), rng.integers(0, n_folds, len(idd))
    Xs, ws, Xt, wt = Xm[im], wm[im], Xd[idd], wd[idd]
    models = Parallel(n_jobs=n_folds)(delayed(_fit_one)(params, Xs[fm != k], ws[fm != k], Xt[fd != k], wt[fd != k])
                                      for k in range(n_folds))
    n_chunks = max(1, int(threads) // n_folds)
    jobs = [(k, c, True) for k in range(n_folds) for c in np.array_split(im[fm == k], n_chunks) if len(c)]
    rest = np.setdiff1d(np.arange(len(Xm)), im)
    jobs += [(k, c, False) for c in np.array_split(rest, n_chunks) if len(c) for k in range(n_folds)]
    outs = Parallel(n_jobs=int(threads), prefer="threads")(delayed(_predict)(models[k], Xm[c], wm[c]) for k, c, _ in jobs)
    pred = np.zeros(len(Xm))
    for (k, c, own), o in zip(jobs, outs):
        pred[c] += o if own else o / n_folds
    s0 = wm.sum() / pred.sum()
    mult = np.divide(pred * s0, wm, out=np.ones_like(pred), where=wm > 0)
    w = wm * np.minimum(mult, w_max)
    log(f"    GBReweighter: {Xm.shape[1]} variaveis, {n_folds} folds, {len(Xm)} MC x {len(Xd)} dado | {time.time() - t0:.0f} s")
    return w * wm.sum() / w.sum()


def multiplier_summary(w0, w1, w_max):
    ok = w0 > 0
    m = w1[ok] / w0[ok]
    return {"min": float(m.min()), "median": float(np.median(m)), "max": float(m.max()),
            "at_w_max_fraction": float((m >= 0.999 * w_max).mean())}


def closure_auc(w_mc, Xm, Xd, w_data, n_max=200_000, seed=1):
    """(AUC, fpr, tpr) de um BDT dado x MC fora do fold. sWeights negativos entram como 0."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.model_selection import KFold

    Xm, Xd = np.asarray(Xm, float), np.asarray(Xd, float)
    rng = np.random.default_rng(seed)
    im = rng.choice(len(Xm), min(n_max, len(Xm)), replace=False)
    idd = rng.choice(len(Xd), min(n_max, len(Xd)), replace=False)
    wm, wd = np.asarray(w_mc, float)[im], np.clip(np.asarray(w_data, float)[idd], 0, None)
    X = np.vstack([Xm[im], Xd[idd]])
    y = np.r_[np.zeros(len(im)), np.ones(len(idd))]
    w = np.r_[wm / wm.sum(), wd / wd.sum()] * 1e4
    out = np.zeros(len(y))
    for tr, te in KFold(3, shuffle=True, random_state=seed).split(X):
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.1, random_state=seed)
        clf.fit(X[tr], y[tr], sample_weight=w[tr])
        out[te] = clf.predict_proba(X[te])[:, 1]
    fpr, tpr, _ = roc_curve(y, out, sample_weight=w)
    return float(roc_auc_score(y, out, sample_weight=w)), fpr, tpr


def matrix(df, names):
    """Matriz (n x variaveis) com inf/nan trocados por -999 (o GBReweighter nao aceita nan)."""
    X = np.column_stack([df[n].to_numpy(float) for n in names])
    X[~np.isfinite(X)] = -999.0
    return X
