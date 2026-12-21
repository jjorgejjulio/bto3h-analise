"""Correcao do MC de sinal (etapa 6), padrao hep_ml/LHCb: UM GBReweighter por bloco de run com todas as variaveis
juntas (nLongTracks + Dalitz + cinematica + vertice + variaveis do MVA), alvo = dado sWeighted. Sem PID.

  1. Cada bloco: 30% do MC e do dado separados como TESTE (correction.test_fraction), que o Optuna nunca ve.
  2. Hiperparametros (um conjunto por canal, o mesmo em todos os blocos): Optuna (TPE, seed fixa, sqlite), 2 folds
     nos outros 70%: em cada fold k, o reweighter treina no outro fold e o MC do fold k (pesado) e comparado com o
     DADO do fold k (que o reweighter nao viu), variavel por variavel de treino: chi2/ndf dos histogramas
     normalizados (bins em quantis do dado, como nos plots de validacao). Objetivo = media dos chi2/ndf (variaveis e
     folds) + lambda_neff (1 - N_eff/N) + lambda_cap (fracao no teto).
  3. Teste: o reweighter (melhores parametros) treina nos 70% e pesa o MC de teste (media dos 2 folds); fechamento no
     teste (bootstrap) para MC sem correcao, correcao antiga (refeita nos mesmos 70%) e correcao nova.
  4. Producao: 2 folds em TODOS os eventos -- cada candidato recebe o peso do modelo que nao o viu.
       w_mc     = reweighter principal              (peso do sinal no MVA)
       w_mc_alt = 2o melhor trial do Optuna (ou sem as variaveis do Dalitz)   (sistematica)
       w_acc    = nLongTracks + cinematica/vertice do B, SEM Dalitz            (eficiencia no Dalitz)
     Teto w_max no multiplicador e o log limitado ao intervalo do treino; cada bloco escalado para o N_sig dele.
"""

import datetime
import hashlib
import os
import time

import numpy as np
import yaml

from . import mcreweight as mcr

PARAM_KEYS = ("max_depth", "n_estimators", "learning_rate", "min_samples_leaf", "loss_regularization", "subsample")
DEFAULT_PARAMS = {"max_depth": 5, "n_estimators": 200, "learning_rate": 0.1, "min_samples_leaf": 500,
                  "loss_regularization": 5.0, "subsample": 1.0}
DEFAULT_SPACE = {"max_depth": [2, 6], "n_estimators": [50, 600], "learning_rate": [0.01, 0.3],
                 "min_samples_leaf": [50, 3000], "loss_regularization": [1.0, 50.0], "subsample": [0.5, 1.0]}
MIN_EVENTS = 50


def settings(cfg):
    """Bloco correction do splot.yaml com os defaults."""
    c = dict(cfg.get("correction") or {})
    c.setdefault("seed", 12345)
    c.setdefault("test_fraction", 0.30)
    c.setdefault("n_folds", 2)
    c.setdefault("n_max", 200_000)
    c.setdefault("w_max", 20.0)
    c.setdefault("w_max_scan", [3.0, 5.0, 10.0, 1e9])
    c["params"] = {**DEFAULT_PARAMS, **(c.get("params") or {})}
    o = dict(c.get("optuna") or {})
    o.setdefault("mode", "auto")
    o.setdefault("n_trials", 30)
    o.setdefault("timeout_s", 5400)
    o.setdefault("n_max_per_block", 40000)
    o.setdefault("n_parallel", 1)
    o.setdefault("lambda_neff", 1.0)
    o.setdefault("lambda_cap", 5.0)
    o.setdefault("n_bins", 30)
    o["space"] = {**DEFAULT_SPACE, **(o.get("space") or {})}
    if o["mode"] not in ("auto", "always", "never"):
        raise ValueError(f"splot.yaml: correction.optuna.mode={o['mode']!r} (auto | always | never)")
    c["optuna"] = o
    c.setdefault("alt", "second_trial")
    if c["alt"] not in ("second_trial", "no_dalitz"):
        raise ValueError(f"splot.yaml: correction.alt={c['alt']!r} (second_trial | no_dalitz)")
    cl = dict(c.get("closure") or {})
    cl.setdefault("classifier", {"max_depth": 5, "max_iter": 300, "learning_rate": 0.1, "min_samples_leaf": 100})
    cl.setdefault("n_folds", 2)
    cl.setdefault("n_max", 200_000)
    cl.setdefault("n_bootstrap", 100)
    cl.setdefault("top_fpr", 0.02)
    c["closure"] = cl
    return c


# ------------------------------------------------------------------------------------------------------ pesos

def block_scale(w, blocks_m, n_sig):
    """Cada bloco b passa a somar len(w) * N_sig(b) / N_sig(total) (o MC de um bloco pesa o sinal do bloco)."""
    out = np.array(w, float)
    tot = float(sum(n_sig.values()))
    for b, nb in n_sig.items():
        sel = blocks_m == b
        s = out[sel].sum()
        if s > 0:
            out[sel] *= len(out) * (nb / tot) / s
    return out


def _fit_many(tasks, threads):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=max(1, min(len(tasks), mcr.n_jobs(threads))))(delayed(mcr.fit_model)(*t) for t in tasks)


def kfold_blocks(params, Xm, Xd, wd, bm, bd, blocks, train_m, train_d, n_folds=2, n_max=None, w_max=5.0, seed=0,
                 threads=None, apply_m=None, wm=None):
    """GBReweighter por bloco em k folds, todos os treinos num Parallel so.

    train_m / train_d / apply_m: indices (no MC / dado dos blocos). -> {"w": pesos de train_m (cada um do modelo que
    nao o viu; capados por bloco, soma = numero de eventos do bloco), "at_cap", "at_log", "fold_m" (fold proprio; -1 =
    fora da subamostra de treino, peso = media dos modelos), "fold_d", "w_apply", "w_apply_raw" (sem teto),
    "at_cap_apply", "at_log_apply"}."""
    train_m, train_d = np.asarray(train_m), np.asarray(train_d)
    apply_m = None if apply_m is None else np.asarray(apply_m)
    plan, tasks = {}, []
    for ib, b in enumerate(blocks):
        rng = np.random.default_rng(seed + 1000 * ib)
        rm, rd = train_m[bm[train_m] == b], train_d[bd[train_d] == b]
        sm = rm[mcr._subsample(len(rm), n_max, rng)]
        sd = rd[mcr._subsample(len(rd), n_max, rng)]
        fm, fd = rng.integers(0, n_folds, len(sm)), rng.integers(0, n_folds, len(sd))
        ok = all(((fm != k).sum() >= MIN_EVENTS and (fd != k).sum() >= MIN_EVENTS) for k in range(n_folds))
        first = len(tasks)
        if ok:
            for k in range(n_folds):
                tasks.append((params, Xm[sm[fm != k]],
                              wm[sm[fm != k]] if wm is not None else np.ones(int((fm != k).sum())), Xd[sd[fd != k]],
                              wd[sd[fd != k]], seed + 17 * ib + k))
        plan[b] = (rm, rd, sm, sd, fm, fd, ok, first)
    models = _fit_many(tasks, threads) if tasks else []

    pos_m = {r: i for i, r in enumerate(train_m)}
    pos_d = {r: i for i, r in enumerate(train_d)}
    w, at_cap, at_log = np.ones(len(train_m)), np.zeros(len(train_m), bool), np.zeros(len(train_m), bool)
    fold_m, fold_d = np.full(len(train_m), -1), np.full(len(train_d), -1)
    out_apply = None if apply_m is None else (np.ones(len(apply_m)), np.zeros(len(apply_m), bool),
                                             np.zeros(len(apply_m), bool), np.ones(len(apply_m)))
    for b, (rm, rd, sm, sd, fm, fd, ok, first) in plan.items():
        idx_m = np.array([pos_m[r] for r in rm], dtype=int)
        if not ok:
            if len(rm):
                print(f"    [AVISO] bloco {b}: poucos eventos ({len(sm)} MC, {len(sd)} dado) -- sem reweighter (peso 1)")
            continue
        mods = models[first:first + n_folds]
        mult, lim = np.zeros(len(rm)), np.zeros(len(rm), bool)
        where = {r: i for i, r in enumerate(rm)}
        own = np.zeros(len(rm), bool)
        for k in range(n_folds):
            rows = np.array([where[r] for r in sm[fm == k]], dtype=int)
            if len(rows):
                f, a = mcr.log_multiplier(mods[k], Xm[rm[rows]])
                mult[rows], lim[rows], own[rows] = np.exp(f), a, True
                fold_m[idx_m[rows]] = k
        for k in range(n_folds):
            fold_d[np.array([pos_d[r] for r in sd[fd == k]], dtype=int)] = k

        def mean_models(X):
            m, a = np.zeros(len(X)), np.zeros(len(X), bool)
            for mod in mods:
                f, l_ = mcr.log_multiplier(mod, X)
                m += np.exp(f) / n_folds
                a |= l_
            return m, a
        rest = np.flatnonzero(~own)
        if len(rest):
            mult[rest], lim[rest] = mean_models(Xm[rm[rest]])
        wb, cb = mcr.capped(np.ones(len(rm)), mult, w_max)
        w[idx_m], at_cap[idx_m], at_log[idx_m] = wb, cb, lim
        if apply_m is not None:
            ia = np.flatnonzero(bm[apply_m] == b)
            if len(ia):
                ma, la = mean_models(Xm[apply_m[ia]])
                s0 = len(rm) / mult.sum()
                out_apply[0][ia] = np.minimum(ma * s0, w_max)
                out_apply[1][ia] = ma * s0 >= w_max
                out_apply[2][ia] = la
                out_apply[3][ia] = ma * s0
    res = {"w": w, "at_cap": at_cap, "at_log": at_log, "fold_m": fold_m, "fold_d": fold_d}
    if apply_m is not None:
        res["w_apply"], res["at_cap_apply"], res["at_log_apply"], res["w_apply_raw"] = out_apply
    return res


def legacy(Xs, wd, bm, bd, blocks, n_sig, nlt_m, nlt_d, train_m, train_d, legacy_cfg, threads=None, seed=42):
    """Correcao ANTIGA refeita para comparar: w_nLT (histograma) -> GBReweighter Dalitz -> cinematica + vertice, cada um
    com 3 folds no MC de todos os blocos juntos, treinada so em train_m / train_d. Devolve os pesos de TODO o MC dos
    blocos (train: fora do fold; o resto: media dos folds) e as fracoes no teto e no limite do log de cada passo."""
    n = len(bm)
    test_m = np.setdiff1d(np.arange(n), train_m)
    w0 = np.zeros(n)
    for b in blocks:
        sm, sd = bm == b, bd == b
        tr_m = np.intersect1d(np.flatnonzero(sm), train_m)
        tr_d = np.intersect1d(np.flatnonzero(sd), train_d)
        if not len(tr_m) or not len(tr_d):
            continue
        _, edges, ratio = mcr.nlt_weights(nlt_d[tr_d], wd[tr_d], nlt_m[tr_m], legacy_cfg["nlt_bins"])
        w0[sm] = ratio[np.clip(np.digitize(nlt_m[sm], edges) - 1, 0, len(ratio) - 1)]
    w_nlt = block_scale(w0, bm, n_sig)
    info, w = {}, w_nlt.copy()
    for step in ("DP", "KV"):
        X = Xs[step]
        if X is None:
            continue
        Xm, Xd = X
        r = mcr.folding(legacy_cfg["params"][step], Xm[train_m], w[train_m], Xd[train_d], wd[train_d],
                        n_folds=legacy_cfg["folds"], n_max=legacy_cfg["n_max"], seed=seed, threads=threads,
                        X_apply=Xm[test_m])
        w_tr, at_tr = mcr.capped(w[train_m], r["mult"], legacy_cfg["w_max"])
        s0 = w[train_m].sum() / (w[train_m] * r["mult"]).sum()
        m_te = r["mult_apply"] * s0
        new = w.copy()
        new[train_m] = w_tr
        new[test_m] = w[test_m] * np.minimum(m_te, legacy_cfg["w_max"])
        at = np.zeros(n, bool)
        at[train_m], at[test_m] = at_tr, m_te >= legacy_cfg["w_max"]
        lim = np.zeros(n, bool)
        lim[train_m], lim[test_m] = r["at_log_limit"], r["at_log_limit_apply"]
        info[step] = {"at_w_max_fraction": float(at.mean()), "at_log_limit_fraction": float(lim.mean()),
                      "per_block": {b: {"at_w_max_fraction": float(at[bm == b].mean()),
                                        "at_log_limit_fraction": float(lim[bm == b].mean())} for b in blocks}}
        w = new
    return block_scale(w, bm, n_sig), w_nlt, info


# --------------------------------------------------------------------------------------------------------- Optuna

def _fingerprint(channel, names, n_m, n_d, extra=""):
    h = hashlib.sha1(f"{channel}|{','.join(names)}|{n_m}|{n_d}|{extra}".encode()).hexdigest()[:10]
    return f"splot_{channel}_{h}"


def quantile_edges(x, n_bins):
    """Bordas em quantis de x (None se a variavel tem menos de 3 valores distintos)."""
    x = np.asarray(x, float)
    e = np.unique(np.quantile(x[np.isfinite(x)], np.linspace(0, 1, int(n_bins) + 1)))
    return e if len(e) > 2 else None


def chi2_ndf_hist(xm, wm, xd, wd, e):
    """chi2/ndf entre os histogramas normalizados de MC (pesos wm) e dado (sWeights wd), bins e."""
    def h(x, w):
        x = np.clip(x, e[0], e[-1])
        a = np.histogram(x, e, weights=w)[0]
        v = np.histogram(x, e, weights=w ** 2)[0]
        s = a.sum()
        return a / s, np.sqrt(np.clip(v, 0, None)) / abs(s)
    (a, sa), (b, sb) = h(xm, wm), h(xd, wd)
    den = sa ** 2 + sb ** 2
    ok = den > 0
    return float(((a - b)[ok] ** 2 / den[ok]).sum() / max(int(ok.sum()) - 1, 1))


def chi2_score(Xm, wm, Xd, wd, edges):
    """Media dos chi2/ndf das variaveis (colunas) com bordas."""
    vals = [chi2_ndf_hist(Xm[:, j], wm, Xd[:, j], wd, e) for j, e in enumerate(edges) if e is not None]
    return float(np.mean(vals)) if vals else 0.0


def suggest(trial, space):
    s = space
    return {"max_depth": trial.suggest_int("max_depth", int(s["max_depth"][0]), int(s["max_depth"][1])),
            "n_estimators": trial.suggest_int("n_estimators", int(s["n_estimators"][0]), int(s["n_estimators"][1])),
            "learning_rate": trial.suggest_float("learning_rate", *map(float, s["learning_rate"]), log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", int(s["min_samples_leaf"][0]),
                                                  int(s["min_samples_leaf"][1]), log=True),
            "loss_regularization": trial.suggest_float("loss_regularization", *map(float, s["loss_regularization"]),
                                                       log=True),
            "subsample": trial.suggest_float("subsample", *map(float, s["subsample"]))}


def optimize(channel, Xm, Xd, wd, bm, bd, blocks, n_sig, train_m, train_d, c, out_dir, threads=None, log=print,
             wm=None, check=None):
    """Estudo do Optuna nos 70% (2 folds). check = (MC, dado) de variaveis que nao entram no treino mas entram no chi2
    do objetivo. -> {"best": params, "second": params, "trials": [...], ...}."""
    try:
        import optuna
    except ImportError as e:
        raise ImportError("falta o optuna (pip install optuna) -- ou correction.optuna.mode: never no splot.yaml") from e
    o = c["optuna"]
    rng = np.random.default_rng(c["seed"])
    tm, td = [], []
    for b in blocks:
        rm, rd = train_m[bm[train_m] == b], train_d[bd[train_d] == b]
        tm.append(rm[mcr._subsample(len(rm), o["n_max_per_block"], rng)])
        td.append(rd[mcr._subsample(len(rd), o["n_max_per_block"], rng)])
    tm, td = np.concatenate(tm), np.concatenate(td)
    os.makedirs(out_dir, exist_ok=True)
    storage = f"sqlite:///{os.path.abspath(os.path.join(out_dir, f'optuna_{channel}.sqlite'))}"
    Cm, Cd = (np.hstack([Xm, check[0]]), np.hstack([Xd, check[1]])) if check is not None else (Xm, Xd)
    name = _fingerprint(channel, [str(Xm.shape[1]), str(Cm.shape[1])], len(tm), len(td),
                        str(sorted(o["space"].items())) + f"|nlt|{c['w_max']}|chi2|{o['n_bins']}|{o['lambda_neff']}|{o['lambda_cap']}")
    edges = [quantile_edges(Cd[td, j], o["n_bins"]) for j in range(Cd.shape[1])]
    sampler = optuna.samplers.TPESampler(seed=int(c["seed"]), constant_liar=True)
    study = optuna.create_study(study_name=name, storage=storage, sampler=sampler, direction="minimize",
                                load_if_exists=True)

    def objective(trial):
        p = suggest(trial, o["space"])
        t0 = time.time()
        r = kfold_blocks(p, Xm, Xd, wd, bm, bd, blocks, tm, td, n_folds=2, n_max=None, w_max=c["w_max"],
                         seed=int(c["seed"]), threads=threads, wm=wm)
        w = block_scale((wm[tm] if wm is not None else 1.0) * r["w"], bm[tm], n_sig)
        chis = []
        for k in (0, 1):
            sm, sd = r["fold_m"] == k, r["fold_d"] == k
            chis.append(chi2_score(Cm[tm[sm]], w[sm], Cd[td[sd]], wd[td[sd]], edges))
        chi = float(np.mean(chis))
        neff = mcr.n_eff(w) / len(w)
        cap = float(r["at_cap"].mean())
        value = chi + o["lambda_neff"] * (1 - neff) + o["lambda_cap"] * cap
        trial.set_user_attr("chi2_ndf", [float(x) for x in chis])
        trial.set_user_attr("neff_fraction", neff)
        trial.set_user_attr("at_cap_fraction", cap)
        log(f"[SPLOT {channel}] optuna #{trial.number}: {p} -> chi2/ndf {chis[0]:.3f}/{chis[1]:.3f}, N_eff/N {neff:.3f}, "
            f"teto {cap:.4f} => {value:.4f} ({time.time() - t0:.0f} s)")
        return value

    if not study.trials:
        for p in o.get("start") or []:
            study.enqueue_trial(dict(p))
    patience = int(o.get("patience") or 0)

    def no_progress(st, _):
        ok = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if patience and ok:
            best = min(ok, key=lambda t: t.value).number
            if sum(t.number > best for t in ok) >= patience:
                log(f"[SPLOT {channel}] optuna: {patience} trials sem melhorar o trial #{best} -> para")
                st.stop()

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    left = int(o["n_trials"]) - len(done)
    if left > 0:
        log(f"[SPLOT {channel}] optuna: {len(done)} trials prontos, ate mais {left} (timeout {o['timeout_s']} s, "
            f"para apos {patience} sem melhora) | {storage}")
        study.optimize(objective, n_trials=left, timeout=float(o["timeout_s"]), gc_after_trial=True,
                       n_jobs=max(1, int(o["n_parallel"])), callbacks=[no_progress])
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    if not done:
        raise RuntimeError(f"sPlot {channel}: nenhum trial do Optuna terminou")
    best = done[0]
    second = next((t for t in done[1:] if t.params != best.params), None)

    def pack(t):
        return {"params": _clean(t.params), "value": float(t.value), "chi2_ndf_folds": t.user_attrs.get("chi2_ndf"),
                "neff_fraction": t.user_attrs.get("neff_fraction"), "at_cap_fraction": t.user_attrs.get("at_cap_fraction"),
                "trial": int(t.number)}
    return {"best": pack(best), "second": pack(second) if second else None, "n_trials": len(done),
            "study": name, "storage": storage,
            "trials": [{"number": int(t.number), "value": float(t.value), **_clean(t.params)}
                       for t in sorted(done, key=lambda t: t.number)]}


def _clean(p):
    return {k: (int(v) if k in mcr.INT_PARAMS else round(float(v), 6)) for k, v in p.items()}


def save_best(channel, opt, path, log=print):
    """Grava os melhores hiperparametros do canal no bloco optuna_best: do fim do splot.yaml (com trava de arquivo:
    os 4 canais podem rodar ao mesmo tempo). O resto do arquivo (e os comentarios) fica intacto."""
    marker = "optuna_best:"
    lock = open(path + ".lock", "w")
    try:
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:
            pass
        with open(path) as f:
            text = f.read()
        i = text.find("\n" + marker)
        head, block = (text[:i + 1], text[i + 1:]) if i >= 0 else (text.rstrip("\n") + "\n\n", marker + " {}\n")
        cur = (yaml.safe_load(block) or {}).get("optuna_best") or {}
        cur[channel] = {"vars": opt.get("vars"), "params": opt["best"]["params"], "value": opt["best"]["value"],
                        "second": opt["second"]["params"] if opt.get("second") else None,
                        "n_trials": opt["n_trials"], "study": opt["study"],
                        "date": datetime.date.today().isoformat()}
        new = yaml.safe_dump({"optuna_best": cur}, default_flow_style=None, sort_keys=False, width=1000)
        with open(path + ".tmp", "w") as f:
            f.write(head + new)
        os.replace(path + ".tmp", path)
        log(f"[SPLOT {channel}] melhores hiperparametros gravados em {path} (optuna_best.{channel})")
    finally:
        lock.close()


# ------------------------------------------------------------------------------------------------- diagnostico

def _wcdf(x, w, grid):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return np.interp(grid, x[o], cw / cw[-1], left=0.0, right=1.0) if len(x) and cw[-1] > 0 else np.zeros(len(grid))


def top_score_report(top_idx, cols_d, w_d, cols_m, w_m, names, mass_d=None, n_show=8):
    """Onde ficam os eventos de dado com score de 'dado' acima do corte da ROC (perto da origem): distancia KS de
    cada variavel entre esses eventos (contagem, sem peso) e o MC corrigido, os quantis 10/50/90 de cada um, a fracao
    com sWeight negativo e a massa do B deles (pico ou sidebands)."""
    top = np.zeros(len(w_d), bool)
    top[top_idx] = True
    rows = []
    for n in names:
        xd, xm = np.asarray(cols_d[n], float), np.asarray(cols_m[n], float)
        okd, okm = np.isfinite(xd), np.isfinite(xm)
        xt = xd[top & okd]
        wt = np.ones(len(xt))   # os EVENTOS acima do corte (sem peso: muitos tem sWeight negativo -- sao fundo)
        if len(xt) < 10:
            continue
        grid = np.quantile(np.r_[xt, xm[okm]], np.linspace(0, 1, 200))
        ks = float(np.max(np.abs(_wcdf(xt, wt, grid) - _wcdf(xm[okm], w_m[okm], grid))))

        def q(x, w):
            o = np.argsort(x)
            c = np.cumsum(w[o]) / w[o].sum()
            return [float(x[o][min(np.searchsorted(c, p), len(x) - 1)]) for p in (0.1, 0.5, 0.9)]
        rows.append({"variable": n, "ks_top_vs_mc": round(ks, 4), "q10_50_90_top": q(xt, wt),
                     "q10_50_90_mc": q(xm[okm], w_m[okm]),
                     "q10_50_90_data": q(xd[okd], np.clip(w_d[okd], 0, None))})
    rows.sort(key=lambda r: -r["ks_top_vs_mc"])
    out = {"n_top": int(top.sum()), "negative_sweight_fraction": float((w_d[top] < 0).mean()) if top.any() else None,
           "variables": rows[:n_show]}
    if mass_d is not None and top.any():
        m = np.asarray(mass_d, float)
        out["mass_top_q10_50_90"] = [float(v) for v in np.quantile(m[top], [0.1, 0.5, 0.9])]
        out["mass_all_q10_50_90"] = [float(v) for v in np.quantile(m, [0.1, 0.5, 0.9])]
    return out


def summary_weights(w, at_cap, at_log, bm, blocks):
    def one(sel):
        return {"n": int(sel.sum()), "n_eff": mcr.n_eff(w[sel]),
                "at_w_max_fraction": float(at_cap[sel].mean()) if sel.any() else None,
                "at_log_limit_fraction": float(at_log[sel].mean()) if sel.any() else None}
    return {"total": one(np.ones(len(w), bool)), "per_block": {b: one(bm == b) for b in blocks}}
