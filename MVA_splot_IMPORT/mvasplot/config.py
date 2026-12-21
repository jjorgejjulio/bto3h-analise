"""Leitura do config.yaml (com heranca por base:), canais, nomes das branches e caminhos de entrada/saida."""

import glob
import os
import sys

import yaml

STEPS = ("splot", "train", "apply", "threshold", "final")
SWITCHES = ("splot", "splot_plots", "train", "apply", "threshold", "apply_threshold")
RENAMED = {"output_dir": "output.dir", "final_dir": "output.root_dir",
           "threshold.weighted_mc_efficiency": "threshold.mc_weight (splot | null | <branch do MC>)",
           "branches.aliases": "mva.features.<variavel>.branch (e os nomes do bloco engineered)",
           "plots.labels": "mva.features.<variavel>.label", "plots.log_y": "mva.features.<variavel>.log_y"}
ROOT_NAMES = {"root_uncut": "{kind}/{name}_mva.root", "root_cut": "{kind}/{name}_mvacut.root"}


def _merge(base, over):
    """over por cima de base; dicionarios se juntam chave a chave, o resto (listas, numeros) e trocado."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _get(cfg, dotted):
    node = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def load(path):
    """config.yaml -> dict. Com base: <outro yaml>, o arquivo so precisa ter o que muda (o resto vem da base)."""
    path = os.path.abspath(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        base = os.path.expandvars(os.path.expanduser(str(base)))
        cfg = _merge(load(base if os.path.isabs(base) else os.path.join(os.path.dirname(path), base)), cfg)
    old = [k for k in RENAMED if _get(cfg, k) is not None]
    if old:
        raise ValueError(f"{path}: chaves que mudaram de nome: " + "; ".join(f"{k} -> {RENAMED[k]}" for k in old))
    cfg["_path"] = path
    cfg["_dir"] = os.path.dirname(path)
    return cfg


def resolve(cfg, path):
    if path in (None, ""):
        return None
    path = os.path.expandvars(os.path.expanduser(str(path)))
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(cfg["_dir"], path))


def files(cfg, spec, ch=None):
    """Arquivo, glob ou lista -> lista ordenada de arquivos ({CH} = canal)."""
    items = spec if isinstance(spec, (list, tuple)) else [spec]
    out = []
    for item in items:
        if not item:
            continue
        p = resolve(cfg, str(item).replace("{CH}", ch or ""))
        out += sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p]
    return out


def stem(path):
    base = os.path.basename(path)
    return base[:-5] if base.endswith(".root") else base


# ------------------------------------------------------------------------------------------- nomes das branches

def branch_spec(cfg, key, ch=None):
    """Molde da branch: channels.<CH>.branches.<key> se existir, senao branches.<key>."""
    own = (((cfg.get("channels") or {}).get(ch) or {}).get("branches") or {}) if ch else {}
    return own[key] if key in own else (cfg.get("branches") or {}).get(key)


def branch(cfg, key, ch=None, i=None, **kw):
    """Nome da branch: {CH} = canal, {i} = traco 1-3, {c} = X/Y/Z, {ij} = 12/13/23. Uma lista de 3 moldes = um por
    traco (track_momentum: [K1_P{c}, K2_P{c}, Km_P{c}])."""
    spec = branch_spec(cfg, key, ch)
    if spec is None:
        raise KeyError(f"branches.{key} nao definido no config")
    if isinstance(spec, (list, tuple)):
        if i is None or len(spec) != 3:
            raise ValueError(f"branches.{key}: lista so com 3 moldes, um por traco")
        spec = spec[int(i) - 1]
    return str(spec).format(CH=ch or "", i="" if i is None else i, **kw)


def feature_specs(cfg):
    """{variavel do modelo: {branch, label, range, log_y}} de mva.features (uma lista = so os nomes)."""
    f = (cfg.get("mva") or {}).get("features") or {}
    if isinstance(f, (list, tuple)):
        return {str(n): {} for n in f}
    return {str(n): dict(v or {}) for n, v in f.items()}


def feature_names(cfg):
    return list(feature_specs(cfg))


def feature_reading(cfg):
    """({variavel: branch na ntupla} das que tem branch:, cfg com o engineered sem essas variaveis): uma variavel com
    branch: e lida direto dessa branch, mesmo que exista uma receita para ela no engineered."""
    fmap = {n: str(s["branch"]) for n, s in feature_specs(cfg).items() if s.get("branch")}
    eng = {n: s for n, s in (cfg.get("engineered") or {}).items() if n not in fmap}
    return fmap, dict(cfg, engineered=eng)


# ---------------------------------------------------------------------------------------------- etapas e opcoes

def active_channels(cfg):
    return [c for c, spec in (cfg.get("channels") or {}).items() if spec.get("active", True)]


def switches(cfg):
    on = cfg.get("steps") or {}
    unknown = sorted(set(on) - set(SWITCHES))
    if unknown:
        raise ValueError(f"steps: chaves desconhecidas {unknown} (validas: {list(SWITCHES)})")
    return {s: bool(on.get(s, True)) for s in SWITCHES}


def steps(cfg):
    """Etapas que rodam: final grava os .root com o score (sem corte e/ou cortados, ver output)."""
    sw = switches(cfg)
    return {"splot": sw["splot"], "train": sw["train"], "apply": sw["apply"], "threshold": sw["threshold"],
            "final": sw["apply"] or sw["apply_threshold"]}


def use_splot(cfg):
    """true: o threshold e os .root finais usam as saidas do sPlot deste pacote (blocos de run, cross-feeds, pesos do
    MC); false: nao dependem do sPlot (ex.: so aplicar um modelo pronto)."""
    return bool(cfg.get("use_splot", True))


def mc_weight(cfg):
    """Peso do MC na eficiencia do sinal do threshold: "splot" (w_total do sPlot), None (sem peso) ou uma branch do MC."""
    t = cfg.get("threshold") or {}
    v = t.get("mc_weight", "splot") if "mc_weight" in t else ("splot" if use_splot(cfg) else None)
    if v in (None, False, "", "none", "null"):
        return None
    if str(v) == "splot" and not use_splot(cfg):
        raise ValueError("threshold.mc_weight: splot precisa de use_splot: true (sem sPlot: null ou uma branch do MC)")
    return str(v)


def _place(cfg, path, ch):
    p = str(path)
    return resolve(cfg, p.replace("{CH}", ch)) if "{CH}" in p else os.path.join(resolve(cfg, p), ch)


def model_dir(cfg, ch):
    """Pasta do modelo: a do treino deste pacote, ou mva.model_dir (modelo pronto, com steps.train desligado)."""
    custom = (cfg.get("mva") or {}).get("model_dir")
    if not custom:
        return out_dir(cfg, ch, "mva", "models")
    if switches(cfg)["train"]:
        raise ValueError("mva.model_dir aponta um modelo pronto: desligue steps.train, ou use model_dir: null para treinar")
    return resolve(cfg, str(custom).replace("{CH}", ch))


# --------------------------------------------------------------------------------------------- pastas de saida

def _output(cfg):
    return cfg.get("output") or {}


def out_dir(cfg, ch, *parts):
    """<output.dir>/<CH>/<parts>."""
    return os.path.join(resolve(cfg, _output(cfg).get("dir") or "RESULTS"), ch, *parts)


def threshold_dir(cfg, ch):
    """Plots e threshold_<CH>.yaml: output.threshold_dir ({CH} = canal; sem {CH}: <threshold_dir>/<CH>), ou
    <output.dir>/<CH>/threshold."""
    p = _output(cfg).get("threshold_dir")
    return _place(cfg, p, ch) if p else out_dir(cfg, ch, "threshold")


def root_dir(cfg, ch):
    """.root finais: output.root_dir ({CH} = canal; sem {CH}: <root_dir>/<CH>), ou <output.dir>/<CH>/final."""
    p = _output(cfg).get("root_dir")
    return _place(cfg, p, ch) if p else out_dir(cfg, ch, "final")


def _root_name(cfg, key, ch, kind, path):
    """output.root_uncut / root_cut com {name} = arquivo de entrada sem .root, {kind} = data|mc, {CH} = canal; null =
    o arquivo nao e gravado."""
    o = _output(cfg)
    tmpl = o[key] if key in o else ROOT_NAMES[key]
    if not tmpl:
        return None
    name = str(tmpl).format(name=stem(path), kind=kind, CH=ch)
    return os.path.normpath(os.path.join(root_dir(cfg, ch), name if name.endswith(".root") else name + ".root"))


class Channel:
    def __init__(self, name, cfg):
        spec = cfg["channels"][name]
        self.name = name
        self.spec = spec
        self.species = tuple(spec["species"])
        self.charges = tuple(int(q) for q in spec["charges"])
        self.masses = tuple(float(cfg["particle_mass_mev"][s]) for s in self.species)
        self.decay = spec.get("decay", name)
        self.mass_label = spec.get("mass_label", f"$m$({name})")
        self.family = spec.get("family", "hhh")
        self.tree = spec.get("tree", "DecayTree")
        self.identical_pairs = [(i, j) for i, j in ((1, 2), (1, 3), (2, 3))
                                if self.species[i - 1] == self.species[j - 1] and self.charges[i - 1] == self.charges[j - 1]]
        dz = spec.get("dalitz") or {}
        pair = dz.get("pair") or self._default_pair()
        self.pair = tuple(int(p) for p in pair)
        if len(set(self.pair)) != 2 or len(self.pair) != 2 or not set(self.pair) <= {1, 2, 3} or self.species[self.pair[0] - 1] != self.species[self.pair[1] - 1]:
            raise ValueError(f"{name}: dalitz.pair {list(self.pair)} precisa de dois tracos diferentes da mesma especie")
        self.fold = bool(dz.get("fold", tuple(sorted(self.pair)) in self.identical_pairs))
        self.third = ({1, 2, 3} - set(self.pair)).pop()
        # square Dalitz: m' do par sq_pair (a, b) e theta' = angulo entre o terceiro traco e o a no repouso de (a, b);
        # sem sq_pair, vale o pair. Nos nao simetricos e o par em que o MC foi gerado plano (KPIPI e KPIK: 23).
        sq = tuple(int(p) for p in (dz.get("sq_pair") or self.pair))
        if len(set(sq)) != 2 or len(sq) != 2 or not set(sq) <= {1, 2, 3}:
            raise ValueError(f"{name}: dalitz.sq_pair {list(sq)} precisa de dois tracos diferentes")
        if self.fold and set(sq) != set(self.pair):
            raise ValueError(f"{name}: com theta' dobrado (par identico), dalitz.sq_pair tem que ser o pair")
        self.sq = (sq[0], sq[1], ({1, 2, 3} - set(sq)).pop())
        sw = switches(cfg)
        uses_samples = sw["splot"] or sw["train"] or sw["threshold"]
        self.data_files = files(cfg, spec.get("data"), name)
        self.mc_files = files(cfg, spec.get("mc"), name)
        for kind, found in (("data", self.data_files), ("mc", self.mc_files)):
            if uses_samples and not found:
                raise FileNotFoundError(f"{name}: nenhum arquivo em channels.{name}.{kind} ({spec.get(kind)})")
        if not self.data_files and not self.mc_files:
            raise FileNotFoundError(f"{name}: nenhum arquivo em channels.{name}.data nem em channels.{name}.mc")
        # cross-feeds: o sPlot ajusta; sem sPlot (use_splot: false), o threshold ajusta ele mesmo
        fits_xf = sw["splot"] or (sw["threshold"] and not use_splot(cfg))
        self.crossfeeds = {}
        for src, xf in (spec.get("crossfeeds") or {}).items():
            found = files(cfg, xf["file"], name)
            if found:
                self.crossfeeds[src] = dict(xf, file=found[0])
            elif fits_xf:
                raise FileNotFoundError(f"{name}: cross-feed {src} sem arquivo ({xf['file']})")
        needed = {"fit_range_mev": sw["splot"] or sw["threshold"], "sideband_mev": sw["splot"] or sw["threshold"]}
        missing = [k for k, need in needed.items() if need and not spec.get(k)]
        if missing:
            raise ValueError(f"{name}: as etapas ligadas precisam de channels.{name}.{missing}")
        self.fit_range = tuple(float(v) for v in spec["fit_range_mev"]) if spec.get("fit_range_mev") else None
        self.sideband = tuple(float(v) for v in spec["sideband_mev"]) if spec.get("sideband_mev") else None
        self.model = spec.get("mass_model") or {}
        self.threshold_value = spec.get("threshold_value")

    def _default_pair(self):
        if self.identical_pairs:
            return self.identical_pairs[0]
        for i, j in ((1, 2), (1, 3), (2, 3)):
            if self.species[i - 1] == self.species[j - 1]:
                return (i, j)
        raise ValueError(f"{self.name}: nenhum par de tracos da mesma especie (defina dalitz.pair)")

    def track_label(self, cfg, k):
        s, q = self.species[k - 1], self.charges[k - 1]
        tex = cfg.get("latex", {}).get(s, s)
        return f"p{k}: ${tex}{'^{+}' if q > 0 else '^{-}'}$"


def final_paths(cfg, c):
    """{"kind", "uncut", "cut"} (listas na ordem dado + MC; None = arquivo nao gravado) e "report" (mva_cut_<CH>.yaml)."""
    by_kind = [("data", f) for f in c.data_files] + [("mc", f) for f in c.mc_files]
    cut_on = switches(cfg)["apply_threshold"]
    return {"kind": [k for k, _ in by_kind],
            "uncut": [_root_name(cfg, "root_uncut", c.name, k, f) for k, f in by_kind],
            "cut": [_root_name(cfg, "root_cut", c.name, k, f) if cut_on else None for k, f in by_kind],
            "report": os.path.join(root_dir(cfg, c.name), f"mva_cut_{c.name}.yaml")}


def outputs(cfg, ch):
    """Todos os arquivos de saida de cada etapa de um canal."""
    c = Channel(ch, cfg)
    for kind, found in (("data", c.data_files), ("mc", c.mc_files)):
        names = [stem(f) for f in found]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"{ch}: arquivos de {kind} com o mesmo nome {dup}; as saidas usam o nome do arquivo")
    sp, mv = out_dir(cfg, ch, "splot"), out_dir(cfg, ch, "mva")
    by_kind = [("data", f) for f in c.data_files] + [("mc", f) for f in c.mc_files]
    fp = final_paths(cfg, c)
    final = [p for p in fp["uncut"] + fp["cut"] if p]
    clash = sorted({p for p in final if final.count(p) > 1} | (set(final) & {os.path.abspath(f) for f in c.data_files + c.mc_files}))
    if clash:
        raise ValueError(f"{ch}: output.root_uncut/root_cut dao o mesmo arquivo (ou o de entrada) para {clash}; use "
                         f"{{name}} e nomes diferentes nos dois")
    return {
        "splot": [os.path.join(sp, f"sweights_{stem(f)}.root") for f in c.data_files]
                 + [os.path.join(sp, f"mc_weights_{stem(f)}.root") for f in c.mc_files]
                 + [os.path.join(sp, f"splot_summary_{ch}.yaml")],
        "train": [os.path.join(model_dir(cfg, ch), "model_meta.yaml")],
        "apply": [os.path.join(mv, "scores", k, f"scores_{stem(f)}.root") for k, f in by_kind],
        "threshold": [os.path.join(threshold_dir(cfg, ch), f"threshold_{ch}.yaml")],
        "final": final + [fp["report"]],
    }


def workflow_io(cfg, warn=None):
    """{canal: (entradas, saidas)} de cada etapa; canal cujo glob ainda nao acha arquivos fica de fora, com aviso."""
    warn = warn or (lambda msg: print(msg, file=sys.stderr))
    out = {}
    for ch in active_channels(cfg):
        try:
            out[ch] = (inputs(cfg, ch), outputs(cfg, ch))
        except FileNotFoundError as e:
            warn(f"[mvasplot] {ch} fora do workflow: {e}")
    return out


def inputs(cfg, ch):
    c = Channel(ch, cfg)
    out = outputs(cfg, ch)
    sw = switches(cfg)
    raw = c.data_files + c.mc_files
    n_d, n_m = len(c.data_files), len(c.mc_files)
    mc_weights = out["splot"][n_d:n_d + n_m]
    sp = use_splot(cfg)
    train_w = mc_weights if (cfg.get("mva") or {}).get("signal_weights", "select") != "none" else []
    threshold_sp = ([out["splot"][-1]] if sp else [x["file"] for x in c.crossfeeds.values()]) \
        + (mc_weights if mc_weight(cfg) == "splot" else [])
    needs_threshold = sw["apply_threshold"] and c.threshold_value is None
    return {
        "splot": raw + [x["file"] for x in c.crossfeeds.values()],
        "train": raw + train_w,
        "apply": raw + out["train"],
        "threshold": raw + out["apply"] + threshold_sp,
        "final": raw + out["apply"] + (out["threshold"] if needs_threshold else []) + (mc_weights if sp else []),
    }


def background_range(cfg, ch):
    """Massa do fundo do treino (MeV): channels.<CH>.background_min/max_mev, ou os de mva."""
    m = cfg.get("mva") or {}
    lo = ch.spec.get("background_min_mev", m.get("background_min_mev"))
    hi = ch.spec.get("background_max_mev", m.get("background_max_mev"))
    return float(lo), (None if hi is None else float(hi))


def cut_value(cfg, ch):
    """Corte aplicado nos .root finais: None (sem corte), channels.<CH>.threshold_value, ou o do threshold."""
    if not switches(cfg)["apply_threshold"]:
        return None
    if ch.threshold_value is not None:
        return float(ch.threshold_value)
    with open(outputs(cfg, ch.name)["threshold"][0]) as f:
        return float(yaml.safe_load(f)["cut"])
