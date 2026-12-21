"""ONDE ficam os dados: a entrada bruta (ntuplas) e os datasets ROOT que o pipeline persiste."""

import os
import re

import yaml

from . import channels as chreg

FINAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATHS_CONFIG = os.path.join(FINAL_DIR, "configs", "paths.yaml")

LEVELS = {
    "L0": ("base_sel", "l0"),
    "L1": ("V_K", "l1"),
    "L2": ("PID_LOOSE", "l2"),
    "L3": ("PID_TIGHT", "l3"),
    "L4": ("VETO", "l4"),
}
FOLDER_TO_LEVEL = {folder: level for level, (folder, _) in LEVELS.items()}
CROSSFEED_KINDS = ("study", "final")

DEFAULT_SIGNAL_REGION_MEV = (5200.0, 5333.0)

_DATASET_RE = re.compile(
    r"^(?:.*[\\/])?RESULTS_(?P<ch>[A-Za-z0-9]+)[\\/](?P<folder>base_sel|V_K|PID_LOOSE|PID_TIGHT|VETO)[\\/]"
    r"(?P<name>l[0-4]_(?P<kind>data|mc)_(?P=ch)\.root)$"
)
_ENV_RE = re.compile(r"\$\{(?P<var>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")

_CACHE = {}


def expand(value):
    """${VAR} / ${VAR:-default} (variavel de ambiente) e ~ numa string de caminho."""
    if not isinstance(value, str):
        return value

    def repl(m):
        val = os.environ.get(m.group("var"))
        if val:
            return val
        if m.group("default") is not None:
            return m.group("default")
        raise KeyError(f"configs/paths.yaml: variavel de ambiente {m.group('var')} nao definida (e sem default)")

    return os.path.expanduser(_ENV_RE.sub(repl, value))


def paths_file(paths_config=None):
    """paths.yaml efetivo: o passado, ou BTOHHH_PATHS_CONFIG, ou o padrao."""
    p = paths_config or os.environ.get("BTOHHH_PATHS_CONFIG") or DEFAULT_PATHS_CONFIG
    if not os.path.isabs(p) and not os.path.exists(p):
        p = os.path.join(FINAL_DIR, p)
    return os.path.abspath(p)


def load_paths(paths_config=None):
    path = paths_file(paths_config)
    if not os.path.exists(path):
        return {}
    stamp = os.path.getmtime(path)
    cached = _CACHE.get(path)
    if cached is None or cached[0] != stamp:
        with open(path, "r") as f:
            _CACHE[path] = (stamp, yaml.safe_load(f) or {})
    return _CACHE[path][1]


def _section(paths_config, name):
    return load_paths(paths_config).get(name) or {}


def _required(section, key, where):
    if key not in section or section[key] in (None, ""):
        raise KeyError(f"configs/paths.yaml: '{where}.{key}' nao definido.")
    return section[key]


def _join(directory, name):
    if name is None:
        return None
    name = expand(name)
    return name if os.path.isabs(name) or not directory else os.path.join(expand(directory), name)


def channel_order(paths_config=None):
    """Ordem dos canais do paths.yaml -- tem que ser exatamente a ordem obrigatoria."""
    order = load_paths(paths_config).get("channel_order") or list(chreg.CHANNEL_ORDER)
    if tuple(order) != chreg.CHANNEL_ORDER:
        raise ValueError(f"configs/paths.yaml: channel_order {order} difere da ordem obrigatoria "
                         f"{list(chreg.CHANNEL_ORDER)}")
    return list(order)


def ordered_channels(names, paths_config=None):
    return chreg.ordered(names)


def input_settings(channel, paths_config=None):
    """{"group", "data_pattern", "mc_pattern", "data_tree", "mc_tree", "mcgen_tree", "schema"} do canal, ou None se
    o canal nao esta em input.channels."""
    inp = _section(paths_config, "input")
    entry = (inp.get("channels") or {}).get(channel.upper())
    if entry is None:
        return None
    group_name = entry.get("group")
    merged = _merged_input(channel, paths_config)
    data_dir = merged.get("data_dir", merged.get("dir"))
    mc_dir = merged.get("mc_dir", merged.get("dir"))
    expected_group = chreg.get(channel).tree_group
    if group_name and group_name != expected_group:
        raise ValueError(f"configs/paths.yaml: canal {channel.upper()} no grupo '{group_name}', mas o "
                         f"registro de canais (utils_selections/channels.py) espera '{expected_group}'.")
    return {
        "group": group_name,
        "data_pattern": _join(data_dir, merged.get("data_glob")),
        "mc_pattern": _join(mc_dir, merged.get("mc_glob", merged.get("mc_file"))),
        "data_tree": merged.get("data_tree"),
        "mc_tree": merged.get("mc_tree"),
        "mcgen_tree": merged.get("mcgen_tree"),
        "schema": merged.get("schema", "run3"),
    }


_SAMPLE_NAME_RE = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*$")
SAMPLE_SEP = "__"


def _merged_input(channel, paths_config):
    """Chaves de entrada do canal, por precedencia crescente."""
    inp = _section(paths_config, "input")
    ch = channel.upper()
    entry = (inp.get("channels") or {}).get(ch)
    if entry is None:
        raise KeyError(f"configs/paths.yaml: canal {ch} sem entrada em input.channels")
    group_name = entry.get("group")
    group = (inp.get("groups") or {}).get(group_name) if group_name else {}
    if group_name and group is None:
        raise ValueError(f"configs/paths.yaml: input.channels.{ch}.group='{group_name}' nao existe em input.groups.")
    data = inp.get("data") or {}
    unknown = set(data) - {"dir", "glob", "samples", "fraction"}
    if unknown:
        raise ValueError(f"configs/paths.yaml: input.data com chaves desconhecidas {sorted(unknown)} (use dir, glob, samples, fraction)")
    merged = {k: v for k, v in (("data_dir", data.get("dir")), ("data_glob", data.get("glob")),
                                ("data_samples", data.get("samples")), ("mc_samples", inp.get("mc_samples")))
              if v is not None}
    merged.update(group or {})
    merged.update({k: v for k, v in entry.items() if k != "group"})
    return merged


def data_fraction(paths_config=None):
    """input.data.fraction (0 < f <= 1, default 1): fracao dos eventos de dado usada no pipeline inteiro."""
    f = float((_section(paths_config, "input").get("data") or {}).get("fraction", 1.0))
    if not 0.0 < f <= 1.0:
        raise ValueError(f"configs/paths.yaml: input.data.fraction = {f} (0 < f <= 1)")
    return f


def data_fraction_filter(paths_config=None):
    """Corte do dado bruto que guarda a fracao input.data.fraction dos eventos (deterministico, pelo EVENTNUMBER);
    None com fraction = 1."""
    f = data_fraction(paths_config)
    if f >= 1.0:
        return None
    return f"(EVENTNUMBER % 1000) < {int(round(1000 * f))}"


def input_samples(channel, kind, paths_config=None):
    """{nome_da_amostra: padrao_absoluto} das ntuplas do canal, na ordem do YAML."""
    ch = chreg.get(channel).name
    entry = _merged_input(ch, paths_config)
    s = input_settings(ch, paths_config)
    raw = entry.get(f"{kind}_samples")
    directory = entry.get(f"{kind}_dir") or entry.get("dir")
    if not raw:
        pattern = s["data_pattern"] if kind == "data" else s["mc_pattern"]
        return {"": pattern}
    tag = entry.get("mc_tag", "")
    exclude = set(entry.get(f"{kind}_samples_exclude") or [])
    out = {}
    for name, pattern in raw.items():
        name = str(name)
        if not _SAMPLE_NAME_RE.match(name) or SAMPLE_SEP in name:
            raise ValueError(f"configs/paths.yaml: nome de amostra {name!r} invalido (letras, numeros e _ simples)")
        if name in exclude:
            continue
        if "{tag}" in pattern and not tag:
            raise KeyError(f"configs/paths.yaml: input.channels.{ch}.mc_tag nao definido (modelo {pattern!r})")
        out[name] = _join(directory, pattern.replace("{tag}", tag))
    unknown = exclude - set(raw)
    if unknown:
        raise ValueError(f"configs/paths.yaml: input.channels.{ch}.{kind}_samples_exclude com amostras inexistentes {sorted(unknown)}")
    return out


def sample_files(channel, kind, paths_config=None):
    """{amostra: [arquivos]} -- erro se uma amostra nao casa nenhum arquivo ou se um arquivo cai em duas amostras
    (contagem duplicada)."""
    import glob as _glob

    out, owner = {}, {}
    for name, pattern in input_samples(channel, kind, paths_config).items():
        files = sorted(_glob.glob(pattern or ""))
        if not files:
            raise FileNotFoundError(f"[{channel}] amostra de {kind} {name or '(unica)'!r}: nenhum arquivo casa {pattern} "
                                    f"(configs/paths.yaml; rode tools/inspect_inputs.py)")
        for f in files:
            if f in owner:
                raise ValueError(f"[{channel}] {f} casa as amostras {owner[f]!r} e {name!r} de {kind} -- padroes sobrepostos")
            owner[f] = name
        out[name] = files
    return out


def all_input_files(channel, kind, paths_config=None):
    return [f for files in sample_files(channel, kind, paths_config).values() for f in files]


def results_root(paths_config=None):
    return expand(_section(paths_config, "output").get("results_root")) or "."


def data_root(paths_config=None):
    """output.data_root resolvido (relativo = relativo a pasta FINAL/); None = default."""
    root = _section(paths_config, "output").get("data_root")
    if not root:
        return None
    root = expand(str(root))
    return root if os.path.isabs(root) else os.path.normpath(os.path.join(FINAL_DIR, root))


def n_threads(paths_config=None):
    n = _section(paths_config, "resources").get("n_threads")
    return int(n) if n else None


def _dataset_location(channel, level, kind, results, paths_config, sample=""):
    folder, prefix = LEVELS[level]
    ch = channel
    name = f"{prefix}_{kind}_{ch}{SAMPLE_SEP + sample if sample else ''}.root"
    root = data_root(paths_config)
    if root:
        return os.path.join(root, ch, folder, name)
    return os.path.normpath(os.path.join(
        results if results is not None else results_root(paths_config), f"RESULTS_{ch}", folder, name))


def dataset_sample_path(channel, level, kind, sample, results=None, paths_config=None):
    """Arquivo do nivel para UMA amostra de entrada (l2_data_KKK__2025r1_magdown.root)."""
    return _dataset_location(channel.upper(), level, kind, results, paths_config, sample)


def dataset_files(channel, level, kind, results=None, paths_config=None):
    """Lista CONCRETA dos arquivos do nivel (um por amostra, na ordem do paths.yaml)."""
    return [dataset_sample_path(channel, level, kind, s, results, paths_config)
            for s in input_samples(channel, kind, paths_config)]


def stage_datasets(channel, paths_config=None):
    """[(etapa, pasta, nivel_onde_e_produzido)] das etapas intermediarias GRAVADAS do canal, na ordem."""
    ch = chreg.get(channel).name
    sel = selection_settings(paths_config)
    if not sel["save_stage_datasets"]:
        return []
    out = [(st["name"], st["folder"], "L2") for st in channel_stages(ch, paths_config)[:-1] if st["apply"] and st["save"]]
    for level in ("L3", "L4"):
        stages = level_stages(ch, level, paths_config)
        out += [(st, LEVELS[level][0], level) for st in stages[:-1]]
    return out


def stage_sample_path(channel, stage, kind, sample, results=None, paths_config=None):
    """Arquivo de UMA etapa intermediaria para UMA amostra: <pasta>/<etapa>_<kind>_<CH>__<amostra>.root."""
    ch = chreg.get(channel).name
    found = {st: folder for st, folder, _ in stage_datasets(ch, paths_config)}
    if stage not in found:
        raise KeyError(f"{ch}: etapa {stage!r} nao e gravada (gravadas: {list(found)}; "
                       f"selection.save_stage_datasets / save: false em configs/paths.yaml)")
    name = f"{stage}_{kind}_{ch}{SAMPLE_SEP + sample if sample else ''}.root"
    root = data_root(paths_config)
    if root:
        return os.path.join(root, ch, found[stage], name)
    return os.path.normpath(os.path.join(
        results if results is not None else results_root(paths_config), f"RESULTS_{ch}", found[stage], name))


def stage_files(channel, stage, kind, results=None, paths_config=None):
    """Lista concreta dos arquivos da etapa intermediaria (um por amostra)."""
    return [stage_sample_path(channel, stage, kind, s, results, paths_config)
            for s in input_samples(channel, kind, paths_config)]


def dataset_path(channel, level, kind, results=None, paths_config=None):
    """O nivel do canal INTEIRO (todas as amostras juntas)."""
    ch = channel.upper()
    names = list(input_samples(ch, kind, paths_config))
    if names == [""]:
        return _dataset_location(ch, level, kind, results, paths_config)
    return _dataset_location(ch, level, kind, results, paths_config, "*")


def dataset_pattern(level, kind, results=None, paths_config=None):
    """Caminho com o curinga {channel} (so para configuracoes sem amostras nomeadas)."""
    return _dataset_location("{channel}", level, kind, results, paths_config)


def premva_level(channel):
    """Nivel de entrada do sPlot/MVA: L4 (depois do veto) nos canais que admitem veto, L3 em PPH."""
    return "L4" if chreg.get(channel).veto_allowed else "L3"


_CROSSFEED_RE = re.compile(r"^(?:.*[\\/])?CROSSFEED[\\/](?P<kind>study|final)[\\/](?P<src>[A-Z]+)_(?P<dst>[A-Z]+)\.root$")


def locate_dataset(path, paths_config=None):
    """Caminhos escritos nos YAMLs no formato RESULTS_<CH>/<ETAPA>/l<n>_<kind>_<CH>.root (com qualquer prefixo de
    diretorio) sao redirecionados pra output.data_root quando ele esta definido."""
    if not isinstance(path, str):
        return path
    mx = _CROSSFEED_RE.match(path)
    if mx and not os.path.isabs(path):
        return crossfeed_sample_path(mx.group("src"), mx.group("dst"), mx.group("kind"), paths_config)
    m = _DATASET_RE.match(path)
    if not m:
        return path
    return dataset_path(m.group("ch"), FOLDER_TO_LEVEL[m.group("folder")], m.group("kind"), paths_config=paths_config)


def locate_dataset_files(path, paths_config=None):
    """Como locate_dataset, mas devolve a LISTA concreta de arquivos (um por amostra) quando o caminho esta no
    formato RESULTS_<CH>/<ETAPA>/l<n>_<kind>_<CH>.root."""
    m = _DATASET_RE.match(path) if isinstance(path, str) else None
    if not m:
        return None
    return dataset_files(m.group("ch"), FOLDER_TO_LEVEL[m.group("folder")], m.group("kind"), paths_config=paths_config)


DATA_ROOT_TOKEN = "@data_root"


def expand_data_root(path, paths_config=None):
    """'@data_root/<resto>' -> <output.data_root>/<resto> (onde o FINAL grava os .root)."""
    if not isinstance(path, str) or not path.startswith(DATA_ROOT_TOKEN):
        return path
    root = data_root(paths_config)
    if not root:
        raise ValueError(f"{path}: '{DATA_ROOT_TOKEN}' exige output.data_root definido em configs/paths.yaml")
    return os.path.join(root, path[len(DATA_ROOT_TOKEN):].lstrip("/\\"))


def remap_config_paths(obj, paths_config=None):
    """locate_dataset em todas as strings de um dict/lista carregado de YAML."""
    if isinstance(obj, dict):
        return {k: remap_config_paths(v, paths_config) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap_config_paths(v, paths_config) for v in obj]
    return locate_dataset(obj, paths_config)


def retarget_dataset(path, level):
    """Troca o nivel de um caminho no formato RESULTS_<CH>/<ETAPA>/l<n>_<kind>_<CH>.root (ex."""
    m = _DATASET_RE.match(path) if isinstance(path, str) else None
    if not m:
        return path
    folder, prefix = LEVELS[level]
    return f"{path[:m.start('folder')]}{folder}/{prefix}_{m.group('kind')}_{m.group('ch')}.root"


def crossfeed_name(src, dst):
    return f"{src.upper()}_{dst.upper()}"


def crossfeed_sample_path(src, dst, kind="study", paths_config=None):
    """<data_root>/CROSSFEED/<kind>/<SRC>_<DST>.root (sem data_root: RESULTS_CROSSFEED/<kind>/)."""
    if kind not in CROSSFEED_KINDS:
        raise ValueError(f"cross-feed kind {kind!r} invalido ({CROSSFEED_KINDS})")
    root = data_root(paths_config)
    base = os.path.join(root, "CROSSFEED") if root else os.path.join(results_root(paths_config), "RESULTS_CROSSFEED")
    return os.path.normpath(os.path.join(base, kind, f"{crossfeed_name(src, dst)}.root"))


def crossfeed_results_dir(dst, results=None, paths_config=None):
    """Plots e YAMLs dos cross-feeds que entram no canal DESTINO: RESULTS_<DST>/CROSSFEED/."""
    base = results if results is not None else results_root(paths_config)
    return os.path.normpath(os.path.join(base, f"RESULTS_{dst.upper()}", "CROSSFEED"))


def crossfeed_fit_path(src, dst, kind="study", results=None, paths_config=None):
    return os.path.join(crossfeed_results_dir(dst, results, paths_config),
                        f"fit_{crossfeed_name(src, dst)}_{kind}.yaml")


def splot_weights_path(channel, paths_config=None, sample="", what="sweights"):
    """sWeights (dado) ou pesos do MC (what="mc_weights") de UMA amostra: <what>_<CH>[__<amostra>].root."""
    root = data_root(paths_config)
    ch = channel.upper()
    name = f"{what}_{ch}{SAMPLE_SEP + sample if sample else ''}.root"
    if root:
        return os.path.join(root, ch, "SPLOT", name)
    return os.path.normpath(os.path.join(results_root(paths_config), f"RESULTS_{ch}", "SPLOT", name))


def _result_file(channel, filename, results, paths_config):
    ch = channel.upper()
    base = results if results is not None else results_root(paths_config)
    return os.path.join(base, f"RESULTS_{ch}", "base_sel", filename.format(CH=ch))


def selection_summary_path(channel, results=None, paths_config=None):
    return _result_file(channel, "selection_summary_{CH}.yaml", results, paths_config)


def stage_mass_path(channel, results=None, paths_config=None):
    return _result_file(channel, "stage_mass_{CH}.yaml", results, paths_config)


def stage_dalitz_path(channel, results=None, paths_config=None):
    """Histogramas 2D do Dalitz dos niveis nao gravados (base_sel, V_K), da mesma passada da selecao."""
    return _result_file(channel, "stage_dalitz_{CH}.yaml", results, paths_config)


def selection_settings(paths_config=None):
    """{"stages": [{"name","cuts","folder","apply","save"}], "save_stage_datasets", "channel_config",
    "final_mass_config", "mc_truth", "post_pid_loose"}."""
    sel = _section(paths_config, "selection")
    stages = _required(sel, "stages", "selection")
    out = []
    for i, st in enumerate(stages):
        if not isinstance(st, dict) or not st.get("name") or not st.get("cuts"):
            raise ValueError(f"configs/paths.yaml: selection.stages[{i}] precisa de name e cuts ({st!r})")
        out.append({"name": st["name"], "cuts": st["cuts"], "folder": st.get("folder", st["name"]),
                    "apply": bool(st.get("apply", True)), "save": bool(st.get("save", True)),
                    "channels": [chreg.get(c).name for c in st.get("channels") or []]})
    names = [s["name"] for s in out]
    if len(set(names)) != len(names):
        raise ValueError(f"configs/paths.yaml: nomes repetidos em selection.stages: {names}")
    oc = sel.get("output_columns") or {}
    keep = oc.get("keep", "all") if isinstance(oc, dict) else oc
    return {"stages": out, "save_stage_datasets": bool(sel.get("save_stage_datasets", True)),
            "output_columns": keep,
            "channel_config": sel.get("channel_config"),
            "final_mass_config": sel.get("final_mass_config"), "mc_truth": dict(sel.get("mc_truth") or {}),
            "post_pid_loose": dict(sel.get("post_pid_loose") or {})}


def channel_stages(channel, paths_config=None):
    """Etapas de selection.stages que valem para o canal (sem 'channels' = todos; com = so os listados)."""
    ch = chreg.get(channel).name
    return [st for st in selection_settings(paths_config)["stages"] if not st["channels"] or ch in st["channels"]]


POST_PID_LOOSE_STAGES = ("pid_tight", "veto")
LEVEL_STAGES = {"L3": ("pid_tight",), "L4": ("veto",)}


def post_pid_loose(channel, paths_config=None):
    """Etapas aplicadas depois do PID loose para o canal (selection.post_pid_loose), validadas."""
    ch = chreg.get(channel)
    stages = selection_settings(paths_config)["post_pid_loose"].get(ch.name)
    if stages is None:
        raise KeyError(f"configs/paths.yaml: selection.post_pid_loose.{ch.name} nao definido")
    bad = [s for s in stages if s not in POST_PID_LOOSE_STAGES]
    if bad:
        raise ValueError(f"selection.post_pid_loose.{ch.name}: etapas desconhecidas {bad}")
    if "veto" in stages and not ch.veto_allowed:
        raise ValueError(f"selection.post_pid_loose.{ch.name}: veto PROIBIDO para {ch.name}")
    order = [s for s in POST_PID_LOOSE_STAGES if s in stages]
    if list(stages) != order:
        raise ValueError(f"selection.post_pid_loose.{ch.name}: ordem {stages} != {order}")
    return list(stages)


def level_stages(channel, level, paths_config=None):
    """Etapas cujo registro de selecao efetiva entra no nivel (L3: pid_tight; L4: veto)."""
    return [s for s in post_pid_loose(channel, paths_config) if s in LEVEL_STAGES[level]]


def post_points(channel, paths_config=None):
    """Pontos GRAVADOS depois do PID loose, na ordem."""
    ch = chreg.get(channel).name
    saved = {st for st, _, lvl in stage_datasets(ch, paths_config) if lvl != "L2"}
    points, pending = [{"name": "L2", "stages": []}], []
    for level in ("L3", "L4"):
        stages = level_stages(ch, level, paths_config)
        for i, st in enumerate(stages):
            pending.append(st)
            if i == len(stages) - 1 or st in saved:
                points.append({"name": level if i == len(stages) - 1 else st, "stages": pending})
                pending = []
    return points


def point_index(channel, name, paths_config=None):
    names = [p["name"] for p in post_points(channel, paths_config)]
    if name not in names:
        raise KeyError(f"{chreg.get(channel).name}: ponto {name!r} nao e gravado (pontos: {names})")
    return names.index(name)


def point_files(channel, name, kind, results=None, paths_config=None):
    """Arquivos (um por amostra) de um ponto: nivel (L2/L3/L4) ou etapa intermediaria (pid_tight)."""
    if name in LEVELS:
        return dataset_files(channel, name, kind, results, paths_config)
    return stage_files(channel, name, kind, results, paths_config)


def point_sample_path(channel, name, kind, sample, results=None, paths_config=None):
    if name in LEVELS:
        return dataset_sample_path(channel, name, kind, sample, results, paths_config)
    return stage_sample_path(channel, name, kind, sample, results, paths_config)


def input_point(channel, stage, paths_config=None):
    """Onde um ESTUDO da etapa `stage` (veto) le."""
    cur = None
    for p in post_points(channel, paths_config):
        if stage in p["stages"]:
            return cur["name"], p["stages"][:p["stages"].index(stage)]
        cur = p
    raise KeyError(f"{chreg.get(channel).name}: etapa {stage!r} nao esta em selection.post_pid_loose")


DEFAULT_MASS_WINDOWS = {"fit_mev": (5180.0, 5500.0), "sideband_mev": (5500.0, 5650.0)}


BACKGROUND_ESTIMATES = ("sideband", "fit_window")


def mass_windows(paths_config=None, channel=None):
    """Janelas de massa do B (MeV) dos fits e da sideband (paths.yaml."""
    mw = _section(paths_config, "mass_windows") or {}
    per = {}
    if channel is not None:
        per = (mw.get("channels") or {}).get(chreg.get(channel).name) or {}
    out = {}
    for key, name in (("fit_mev", "fit"), ("sideband_mev", "sideband")):
        lo, hi = (float(x) for x in (per.get(key) or mw.get(key) or DEFAULT_MASS_WINDOWS[key]))
        where = f"mass_windows.channels.{chreg.get(channel).name}.{key}" if per.get(key) else f"mass_windows.{key}"
        if not 1000.0 < lo < hi < 20000.0:
            raise ValueError(f"configs/paths.yaml: {where} = {[lo, hi]} (MeV, lo < hi)")
        out[name] = (lo, hi)
    plot = per.get("sideband_plot_mev") or mw.get("sideband_plot_mev")
    out["sideband_plot"] = tuple(float(x) for x in plot) if plot else None
    est = per.get("background_estimate") or mw.get("background_estimate") or "sideband"
    if est not in BACKGROUND_ESTIMATES:
        raise ValueError(f"configs/paths.yaml: mass_windows background_estimate={est!r} ({' | '.join(BACKGROUND_ESTIMATES)})")
    out["background_estimate"] = est
    unknown = set(mw.get("channels") or {}) - set(chreg.CHANNEL_ORDER)
    if unknown:
        raise ValueError(f"configs/paths.yaml: mass_windows.channels com canais desconhecidos {sorted(unknown)}")
    return out


def mva_background_min_mev(paths_config=None):
    """Fundo do treino do MVA: dado com m > isto (MeV), SEM teto (paths.yaml: mass_windows.mva_background_min_mev)."""
    mw = _section(paths_config, "mass_windows") or {}
    return float(mw.get("mva_background_min_mev", 5500.0))


def reflection_veto_mev(paths_config=None):
    """Janela (MeV) do veto de reflexoes nas sidebands do MVA (paths.yaml."""
    v = (_section(paths_config, "mass_windows") or {}).get("reflection_veto_mev")
    return float(v) if v else None


def stage_cuts_path(channel, stage, paths_config=None):
    for st in selection_settings(paths_config)["stages"]:
        if st["name"] == stage:
            return st["cuts"].replace("{CH}", channel.upper())
    raise KeyError(f"configs/paths.yaml: etapa {stage!r} nao esta em selection.stages")


def selection_stage(stage, paths_config=None):
    for st in selection_settings(paths_config)["stages"]:
        if st["name"] == stage:
            return st
    raise KeyError(f"configs/paths.yaml: etapa {stage!r} nao esta em selection.stages")


def channel_config_path(channel, paths_config=None):
    template = selection_settings(paths_config).get("channel_config")
    return template.replace("{CH}", channel.upper()) if template else None


def load_channel_config(channel, paths_config=None):
    path = channel_config_path(channel, paths_config)
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if str(cfg.get("channel", channel)).upper() != channel.upper():
        raise ValueError(f"{path}: channel={cfg.get('channel')!r} mas o arquivo e do canal {channel.upper()}")
    return cfg


def final_mass_config_path(channel, paths_config=None):
    template = selection_settings(paths_config).get("final_mass_config")
    return template.replace("{CH}", channel.upper()) if template else None


def selection_config_files(channel, paths_config=None):
    """Todos os YAMLs que a selecao acumulada le -- pro Snakemake refazer a etapa quando mudam."""
    files = [os.path.join("configs", "paths.yaml"), os.path.join("configs", "branch_schemas.yaml")]
    cc = channel_config_path(channel, paths_config)
    if cc:
        files.append(cc)
    files += [stage_cuts_path(channel, st["name"], paths_config) for st in channel_stages(channel, paths_config)]
    return list(dict.fromkeys(files))


def stage_config_path(channel, stage, paths_config=None):
    if stage == "base_sel":
        return channel_config_path(channel, paths_config)
    return stage_cuts_path(channel, stage, paths_config)
