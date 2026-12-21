"""Ferramentas da correcao do MC de sinal com o dado sWeighted como alvo (usadas por utils_selections/mccorr.py).

  GBReweighter (hep_ml)
    gb_params        parametros do splot.yaml / Optuna -> kwargs do GBReweighter (subsample e seed vao em gb_args)
    fit_model        um GBReweighter + o intervalo do log do multiplicador no MC de treino
    folding          k folds: cada candidato do MC de treino recebe o multiplicador do modelo que NAO o viu; o MC de
                     X_apply (e o que ficou fora da subamostra de treino) recebe a media dos k modelos
    capped           teto w_max no multiplicador (normalizado a media 1) e soma dos pesos preservada
    negative_weight_treatment   como o hep_ml instalado trata o sWeight negativo do alvo (lido do codigo-fonte)

  Fechamento (classificador FIXO dado x MC)
    weighted_auc     AUC com pesos com sinal (sWeights negativos entram com o sinal -- subtraem o fundo)
    closure          classificador treinado fora do fold (pesos de treino >= 0), AUC com os sWeights com sinal,
                     incerteza por bootstrap, AUC por grupo (bloco), importancia por permutacao e o corte da ROC

  Correcao antiga (so para comparar, refeita em mccorr.legacy): nlt_weights (razao de histogramas do nLongTracks).
"""

import inspect
import os
import sys
import time

import numpy as np

INT_PARAMS = ("n_estimators", "max_depth", "min_samples_leaf")


def n_jobs(n=None):
    """Nucleos que este processo pode usar (limite do container)."""
    if n:
        return int(n)
    try:
        from joblib import cpu_count
        return int(cpu_count())
    except ImportError:
        return os.cpu_count() or 1


def _need_hep_ml():
    try:
        import hep_ml.reweight  # noqa: F401
    except ImportError as e:
        raise ImportError(f"falta o hep_ml no python {sys.executable}: {sys.executable} -m pip install hep_ml") from e


def negative_weight_treatment():
    """Como o GBReweighter do hep_ml instalado usa o sWeight negativo do alvo (lido do codigo, nao suposto)."""
    _need_hep_ml()
    import hep_ml
    from hep_ml.losses import ReweightLossFunction
    src = inspect.getsource(ReweightLossFunction)
    clip = "w_target.clip(0)" in src.replace(" ", "")
    signs = "numpy.sign(sample_weight)" in src
    return {
        "hep_ml_version": getattr(hep_ml, "__version__", "?"),
        "signed_in_tree_building": bool(signs),
        "leaf_sum_clipped_at_zero": bool(clip),
        "text": ("o sWeight negativo entra COM SINAL: na construcao das arvores o evento empurra para o lado oposto "
                 "(signs = (2y-1) sign(w)) e nas folhas as somas de peso do alvo e do MC usam o sinal; so a soma de "
                 "uma folha que fica negativa e levada a 0 (w_target.clip(0)) antes do log((w_alvo + reg)/(w_MC + reg))"
                 if clip and signs else "conferir ReweightLossFunction no hep_ml instalado (formato inesperado)"),
    }


def gb_params(params, seed=None):
    """{max_depth, n_estimators, learning_rate, min_samples_leaf, loss_regularization, subsample} -> kwargs."""
    p = dict(params or {})
    sub = p.pop("subsample", None)
    gb_args = dict(p.pop("gb_args", None) or {})
    if sub is not None and float(sub) < 1.0:
        gb_args["subsample"] = float(sub)
    if seed is not None:
        gb_args.setdefault("random_state", int(seed))
    out = {k: (int(round(float(v))) if k in INT_PARAMS else float(v)) for k, v in p.items()}
    if gb_args:
        out["gb_args"] = gb_args
    return out


def fit_model(params, Xm, wm, Xd, wd, seed=None):
    """(GBReweighter, log-multiplicador minimo, maximo) no MC de treino."""
    _need_hep_ml()
    from hep_ml.reweight import GBReweighter
    rw = GBReweighter(**gb_params(params, seed))
    rw.fit(Xm, Xd, original_weight=wm, target_weight=wd)
    f = rw.gb.decision_function(Xm)
    return rw, float(f.min()), float(f.max())


def log_multiplier(model, X):
    """(log do multiplicador limitado ao intervalo do treino, mascara dos candidatos em que o limite atuou): fora do
    fold, um candidato numa regiao em que o treino so tinha dado nao recebe um multiplicador extrapolado."""
    rw, lo, hi = model
    f = rw.gb.decision_function(X)
    return np.clip(f, lo, hi), (f < lo) | (f > hi)


def _subsample(n, n_max, rng):
    return np.sort(rng.choice(n, n_max, replace=False)) if n_max and n > n_max else np.arange(n)


def folding(params, Xm, wm, Xd, wd, n_folds=2, n_max=None, seed=0, threads=None, X_apply=None):
    """{"mult", "at_log_limit", "mult_apply", "at_log_limit_apply", "n_train_mc", "n_train_data"}.

    Os k modelos treinam numa subamostra (ate n_max de MC e de dado); o MC da subamostra recebe o multiplicador do
    modelo do fold que nao o viu; o resto do MC e o X_apply recebem a media dos k modelos."""
    from joblib import Parallel, delayed
    Xm, Xd = np.asarray(Xm, float), np.asarray(Xd, float)
    wm, wd = np.asarray(wm, float), np.asarray(wd, float)
    rng = np.random.default_rng(seed)
    im, idd = _subsample(len(Xm), n_max, rng), _subsample(len(Xd), n_max, rng)
    fm, fd = rng.integers(0, n_folds, len(im)), rng.integers(0, n_folds, len(idd))
    workers = max(1, min(n_folds, n_jobs(threads)))
    models = Parallel(n_jobs=workers)(
        delayed(fit_model)(params, Xm[im][fm != k], wm[im][fm != k], Xd[idd][fd != k], wd[idd][fd != k], seed + k)
        for k in range(n_folds))
    mult, at_lim = np.zeros(len(Xm)), np.zeros(len(Xm), dtype=bool)
    own = np.zeros(len(Xm), dtype=bool)
    own[im] = True
    for k in range(n_folds):
        rows = im[fm == k]
        if len(rows):
            f, a = log_multiplier(models[k], Xm[rows])
            mult[rows], at_lim[rows] = np.exp(f), a

    def mean_of_models(X):
        m, a = np.zeros(len(X)), np.zeros(len(X), dtype=bool)
        for model in models:
            f, lim = log_multiplier(model, X)
            m += np.exp(f) / n_folds
            a |= lim
        return m, a

    rest = np.flatnonzero(~own)
    if len(rest):
        mult[rest], at_lim[rest] = mean_of_models(Xm[rest])
    out = {"mult": mult, "at_log_limit": at_lim, "n_train_mc": int(len(im)), "n_train_data": int(len(idd))}
    if X_apply is not None:
        out["mult_apply"], out["at_log_limit_apply"] = mean_of_models(np.asarray(X_apply, float))
    return out


def capped(wm, mult, w_max):
    """(pesos, mascara no teto): multiplicador normalizado a media 1 (com os pesos wm), teto w_max, soma de wm."""
    wm, mult = np.asarray(wm, float), np.asarray(mult, float)
    pred = wm * mult
    s0 = wm.sum() / pred.sum() if pred.sum() > 0 else 1.0
    m = mult * s0
    at = m >= w_max
    w = wm * np.minimum(m, w_max)
    return (w * wm.sum() / w.sum() if w.sum() > 0 else w), at


def n_eff(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if (w ** 2).sum() > 0 else 0.0


# ---------------------------------------------------------------------------------------------------- fechamento

def weighted_auc(s_m, w_m, s_d, w_d):
    """P(score do dado > score do MC) com pesos (empates contam 1/2); w_d pode ter sinal (sWeights)."""
    order = np.argsort(s_m, kind="mergesort")
    s_sorted, cw = s_m[order], np.cumsum(w_m[order])
    cw = np.r_[0.0, cw]
    lo = np.searchsorted(s_sorted, s_d, side="left")
    hi = np.searchsorted(s_sorted, s_d, side="right")
    below = cw[lo] + 0.5 * (cw[hi] - cw[lo])
    den = w_d.sum() * w_m.sum()
    return float((w_d * below).sum() / den) if den else float("nan")


def roc_points(s_m, w_m, s_d, w_d, n=400):
    """(fpr, tpr) da ROC (corte no score), com os sWeights com sinal no dado."""
    cuts = np.unique(np.quantile(np.r_[s_m, s_d], np.linspace(0, 1, n)))[::-1]
    fpr = np.array([w_m[s_m >= c].sum() for c in cuts]) / w_m.sum()
    tpr = np.array([w_d[s_d >= c].sum() for c in cuts]) / w_d.sum()
    return np.r_[0.0, fpr, 1.0], np.r_[0.0, tpr, 1.0]


def _classifier(params, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = {"max_depth": 5, "max_iter": 300, "learning_rate": 0.1, "min_samples_leaf": 100}
    p.update(params or {})
    return HistGradientBoostingClassifier(random_state=seed, **p)


def closure(Xm, wm, Xd, wd, clf_params=None, n_folds=2, seed=1, n_max=200_000, n_boot=0, groups_m=None,
            groups_d=None, names=None, importance=False, top_fpr=None):
    """Classificador FIXO dado x MC, fora do fold.

    Treino: pesos >= 0 (o classificador nao aceita peso negativo; dado com sWeight negativo entra com 0), cada classe
    com soma 1. Avaliacao: os sWeights COM SINAL (o fundo se cancela) -- AUC = P(score dado > score MC).
    -> {"auc", "auc_err", "auc_clipped", "fpr", "tpr", "groups": {g: {"auc", "auc_err"}}, "importance": {var: queda do
    AUC}, "top": {"cut", "data_index", "tpr"}, "index_m", "index_d", "score_m", "score_d"}."""
    from sklearn.model_selection import KFold

    Xm, Xd = np.asarray(Xm, float), np.asarray(Xd, float)
    wm, wd = np.asarray(wm, float), np.asarray(wd, float)
    rng = np.random.default_rng(seed)
    im, idd = _subsample(len(Xm), n_max, rng), _subsample(len(Xd), n_max, rng)
    X = np.vstack([Xm[im], Xd[idd]])
    y = np.r_[np.zeros(len(im)), np.ones(len(idd))]
    wm_s, wd_s = wm[im], wd[idd]
    w_train = np.r_[wm_s / wm_s.sum(), np.clip(wd_s, 0, None) / np.clip(wd_s, 0, None).sum()] * 1e4
    score = np.zeros(len(y))
    folds = list(KFold(n_folds, shuffle=True, random_state=seed).split(X))
    models = []
    for tr, te in folds:
        clf = _classifier(clf_params, seed)
        clf.fit(X[tr], y[tr], sample_weight=w_train[tr])
        score[te] = clf.predict_proba(X[te])[:, 1]
        models.append(clf)
    s_m, s_d = score[y == 0], score[y == 1]
    out = {"auc": weighted_auc(s_m, wm_s, s_d, wd_s),
           "auc_clipped": weighted_auc(s_m, wm_s, s_d, np.clip(wd_s, 0, None)),
           "index_m": im, "index_d": idd, "score_m": s_m, "score_d": s_d}
    out["fpr"], out["tpr"] = roc_points(s_m, wm_s, s_d, wd_s)

    def boot(sel_m, sel_d):
        vals = []
        bm, bd = np.flatnonzero(sel_m), np.flatnonzero(sel_d)
        for _ in range(int(n_boot)):
            a = rng.choice(bm, len(bm))
            b = rng.choice(bd, len(bd))
            vals.append(weighted_auc(s_m[a], wm_s[a], s_d[b], wd_s[b]))
        return float(np.std(vals)) if vals else None

    all_m, all_d = np.ones(len(s_m), bool), np.ones(len(s_d), bool)
    out["auc_err"] = boot(all_m, all_d)
    out["groups"] = {}
    if groups_m is not None and groups_d is not None:
        gm, gd = np.asarray(groups_m, dtype=object)[im], np.asarray(groups_d, dtype=object)[idd]
        for g in [g for g in dict.fromkeys(gm) if g != ""]:
            sm_, sd_ = gm == g, gd == g
            if sm_.sum() < 20 or sd_.sum() < 20:
                continue
            out["groups"][g] = {"auc": weighted_auc(s_m[sm_], wm_s[sm_], s_d[sd_], wd_s[sd_]),
                                "auc_err": boot(sm_, sd_), "n_mc": int(sm_.sum()), "n_data": int(sd_.sum())}
    if importance and names is not None:
        w_eval = np.r_[wm_s, wd_s]
        drops = np.zeros(X.shape[1])
        for (tr, te), clf in zip(folds, models):
            yt, wt, Xt = y[te], w_eval[te], X[te].copy()
            base = weighted_auc(score[te][yt == 0], wt[yt == 0], score[te][yt == 1], wt[yt == 1])
            for j in range(X.shape[1]):
                keep = Xt[:, j].copy()
                Xt[:, j] = rng.permutation(keep)
                sp = clf.predict_proba(Xt)[:, 1]
                drops[j] += (abs(base - 0.5) - abs(weighted_auc(sp[yt == 0], wt[yt == 0], sp[yt == 1], wt[yt == 1])
                                                    - 0.5)) / n_folds
                Xt[:, j] = keep
        out["importance"] = {n: float(d) for n, d in sorted(zip(names, drops), key=lambda t: -t[1])}
    if top_fpr:
        order = np.argsort(s_m)[::-1]
        cum = np.cumsum(wm_s[order]) / wm_s.sum()
        cut = float(s_m[order][min(np.searchsorted(cum, top_fpr), len(order) - 1)])
        sel = s_d >= cut
        out["top"] = {"cut": cut, "fpr": float(top_fpr), "tpr": float(wd_s[sel].sum() / wd_s.sum()),
                      "data_index": idd[sel]}
    return out


def matrix(columns, names):
    """Matriz (n x variaveis) com inf/nan trocados por -999 (o GBReweighter nao aceita nan)."""
    X = np.column_stack([np.asarray(columns[n], float) for n in names])
    X[~np.isfinite(X)] = -999.0
    return X


# ------------------------------------------------------------------------------------- correcao antiga (comparacao)

def nlt_weights(nlt_data, w_data, nlt_mc, n_bins):
    """(peso de cada candidato do MC, bordas, razao por bin): razao dado(sWeights) / MC em quantis do dado."""
    nlt_data, nlt_mc = np.asarray(nlt_data, float), np.asarray(nlt_mc, float)
    edges = np.unique(np.quantile(nlt_data, np.linspace(0, 1, int(n_bins) + 1))).astype(float)
    edges[0], edges[-1] = min(nlt_data.min(), nlt_mc.min()), max(nlt_data.max(), nlt_mc.max()) + 1
    h_d = np.histogram(nlt_data, edges, weights=w_data)[0]
    h_m = np.histogram(nlt_mc, edges)[0].astype(float)
    ratio = np.clip(np.where(h_m > 0, (h_d / h_d.sum()) / np.where(h_m > 0, h_m / h_m.sum(), 1.0), 1.0), 0, None)
    return ratio[np.clip(np.digitize(nlt_mc, edges) - 1, 0, len(ratio) - 1)], edges, ratio
