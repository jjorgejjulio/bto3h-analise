"""Le o YAML de comando, acha os arquivos do AP, testa o corte loose no 1o arquivo e submete um DAG do condor."""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import ROOT
import yaml

from skim import xrd_url

HERE = os.path.dirname(os.path.abspath(__file__))

REQUIRED = ("ap_path", "cuts_yaml", "name", "output_dir")
DEFAULTS = {
    "trees": None,
    "copy_trees": None,
    "max_part_gb": 49,
    "files_per_job": 2,
    "compression": 505,
    "job_flavour": "workday",
    "merge_flavour": "tomorrow",
    "cpus_per_job": 1,
    "disk_per_job_gb": 10,
    "lbconda_env": "default",
    "tmp_dir": None,
    "ap_version": None,
    "ap_tags": None,
}

SKIM_SUB = """\
universe                = vanilla
executable              = {jobdir}/run_job.sh
arguments               = {env} skim $(idx)
transfer_input_files    = {jobdir}/skim.py, {jobdir}/job.json, {jobdir}/lists/job_$(idx).txt
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
output                  = {jobdir}/logs/skim_$(idx).out
error                   = {jobdir}/logs/skim_$(idx).err
log                     = {jobdir}/logs/condor.log
request_cpus            = {cpus}
request_memory          = {memory}
request_disk            = {disk}
+JobFlavour             = "{flavour}"
queue
"""

MERGE_SUB = """\
universe                = vanilla
executable              = {jobdir}/run_job.sh
arguments               = {env} merge
transfer_input_files    = {jobdir}/skim.py, {jobdir}/job.json
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
output                  = {jobdir}/logs/merge.out
error                   = {jobdir}/logs/merge.err
log                     = {jobdir}/logs/condor.log
request_cpus            = 1
request_memory          = 2000
+JobFlavour             = "{flavour}"
queue
"""


def fail(msg):
    sys.exit(f"\n[erro] {msg}")


def local_file(path):
    """Arquivo do lado do lxplus (config, cortes, lista .txt): relativo a pasta atual ou a do ap_skim."""
    path = os.path.expanduser(path)
    for base in (os.getcwd(), HERE):
        candidate = os.path.join(base, path)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    fail(f"nao achei o arquivo {path}")


def eos_path(path):
    """root://host//eos/... ou LFN (/lhcb/...) -> /eos/... (caminho do FUSE do lxplus)."""
    path = re.sub(r"^root://[^/]+/+", "/", path.strip())
    if path.startswith("/lhcb/"):
        path = "/eos/lhcb/grid/prod" + path
    return path


def to_url(path):
    return xrd_url(path) if path.startswith("/eos/") else path


def load_config(path):
    with open(local_file(path)) as f:
        user = yaml.safe_load(f) or {}
    missing = [k for k in REQUIRED if not user.get(k)]
    if missing:
        fail(f"faltam no config: {missing}")
    unknown = sorted(set(user) - set(REQUIRED) - set(DEFAULTS))
    if unknown:
        fail(f"chaves desconhecidas no config (erro de digitacao?): {unknown}")
    cfg = {**DEFAULTS, **user}
    for key in ("trees", "copy_trees"):
        if isinstance(cfg[key], str):
            cfg[key] = [cfg[key]]
    if not re.fullmatch(r"[\w.-]+", str(cfg["name"])):
        fail(f"name so pode ter letras, numeros, _ . - : {cfg['name']!r}")
    return cfg


def chosen_cut(var, block):
    """Formato do study_selections ({var: {cuts: [[expr, true, ROTULO]], expr?}}): devolve o corte marcado true."""
    for item in block.get("cuts") or []:
        if not item:
            continue
        expr, use = str(item[0]).strip(), item[1]
        label = item[2] if len(item) > 2 and isinstance(item[2], str) else ("RUN3" if use else None)
        if label != "RUN3" or not expr:
            continue
        target = f"({block['expr']})" if block.get("expr") else var
        if expr[:1] in "<>=!":
            return " && ".join(f"{target} {p.strip()}" for p in expr.split("&&"))
        if not any(op in expr for op in ("<", ">", "==", "!=")):
            return f"{target} == {expr}"
        return expr
    return None


def collect_cuts(node, out):
    for key, val in node.items():
        if isinstance(val, list):
            out += [str(c).strip() for c in val if str(c).strip()]
        elif isinstance(val, dict) and "cuts" in val:
            cut = chosen_cut(key, val)
            if cut:
                out.append(cut)
        elif isinstance(val, dict):
            collect_cuts(val, out)


def load_cut(path):
    """YAML de cortes -> uma expressao C++ (AND de tudo) pro RDataFrame."""
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    cuts = []
    collect_cuts(data, cuts)
    if not cuts:
        fail(f"nenhum corte encontrado em {path}")
    return " && ".join(f"({c})" for c in cuts)


def from_apd(spec, cfg):
    try:
        wg, analysis, sample = spec.split("/", 2)
    except ValueError:
        fail(f"formato do apd e apd:<wg>/<analise>/<nome da amostra>, veio apd:{spec}")
    from apd import AnalysisData
    tags = dict(cfg["ap_tags"] or {})
    if cfg["ap_version"]:
        tags["version"] = cfg["ap_version"]
    try:
        return [str(p) for p in AnalysisData(wg, analysis)(name=sample, **tags)]
    except Exception as e:
        fail(f"o apd nao achou apd:{spec}\n{e}\nconfira o nome da amostra no site do AP "
             f"(ou coloque o diretorio do EOS em ap_path)")


def find_inputs(cfg):
    """ap_path (ou lista): diretorio do EOS, LFN, URL root://, glob, arquivo .root, lista .txt ou apd:<amostra>."""
    items = cfg["ap_path"] if isinstance(cfg["ap_path"], list) else [cfg["ap_path"]]
    files = []
    for item in map(str, items):
        item = item.strip()
        if item.startswith("apd:"):
            files += from_apd(item[4:], cfg)
            continue
        if item.endswith(".txt"):
            with open(local_file(item)) as f:
                lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
            files += [l if l.startswith("root://") else eos_path(l) for l in lines]
            continue
        path = eos_path(item)
        if any(ch in path for ch in "*?["):
            found = sorted(glob.glob(path, recursive=True))
        elif os.path.isdir(path):
            found = []
            for root, dirs, names in os.walk(path):
                dirs.sort()
                found += [os.path.join(root, n) for n in sorted(names) if n.endswith(".root")]
        elif os.path.isfile(path):
            found = [path]
        else:
            fail(f"nao achei {item} (no lxplus o EOS fica montado em /eos)")
        if not found:
            fail(f"nenhum .root em {item}")
        files += found

    urls = [to_url(f) for f in files if f.endswith(".root")]
    return list(dict.fromkeys(urls))


def walk_trees(directory, prefix=""):
    trees = set()
    for key in directory.GetListOfKeys():
        cls, name = key.GetClassName(), key.GetName()
        if cls.startswith("TDirectory"):
            trees |= walk_trees(directory.Get(name), f"{prefix}{name}/")
        elif cls in ("TTree", "TNtuple") or "RNTuple" in cls:
            trees.add(prefix + name)
    return trees


def list_trees(url):
    f = ROOT.TFile.Open(url)
    if not f or f.IsZombie():
        fail(f"nao consegui abrir {url}")
    trees = sorted(walk_trees(f))
    f.Close()
    if not trees:
        fail(f"nenhuma arvore em {url}")
    print(f"arvores no 1o arquivo: {trees}")
    return trees


def is_copy_tree(tree):
    """Arvores que vao inteiras, sem corte: lumi (dados) e verdade do MC (MCDecayTree...)."""
    return "lumi" in tree.lower() or tree.rsplit("/", 1)[-1].startswith("MC")


def has_tree(url, tree):
    f = ROOT.TFile.Open(url)
    ok = bool(f) and not f.IsZombie() and bool(f.Get(tree))
    if f:
        f.Close()
    return ok


CPP_WORDS = {"and", "or", "not", "true", "false"}


def unknown_names(cut, columns):
    """Nomes no corte que nao sao coluna nem funcao: provaveis branches com nome errado."""
    names = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\b(?!\s*[(:])", cut))
    return sorted(names - set(columns) - CPP_WORDS)


def test_cut(files, trees, cut, n_events=2000):
    """Roda o corte em poucos eventos de cada arvore, para achar branch errada ou erro de sintaxe antes de submeter."""
    for tree in trees:
        url = next((u for u in files[:20] if has_tree(u, tree)), None)
        if url is None:
            fail(f"a arvore {tree} nao esta nos primeiros arquivos (confira 'trees' no config)")
        df = ROOT.RDataFrame(tree, url)
        try:
            head = df.Range(n_events)
            n_all, n_pass = head.Count(), head.Filter(cut).Count()
            print(f"teste {tree}: {n_pass.GetValue()}/{n_all.GetValue()} dos primeiros eventos passam no corte")
        except Exception as e:
            suspects = unknown_names(cut, [str(c) for c in df.GetColumnNames()])
            fail(f"o corte nao roda na arvore {tree} de {url}\n{e}\n"
                 f"nomes do corte que nao existem nessa arvore: {suspects}")


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def build_jobdir(jobdir, cfg, cfg_file, cut_file, job, chunks):
    os.makedirs(os.path.join(jobdir, "lists"))
    os.makedirs(os.path.join(jobdir, "logs"))
    for i, chunk in enumerate(chunks):
        write(os.path.join(jobdir, "lists", f"job_{i}.txt"), "\n".join(chunk) + "\n")
    with open(os.path.join(jobdir, "job.json"), "w") as f:
        json.dump(job, f, indent=1)

    for name in ("skim.py", "run_job.sh"):
        shutil.copy(os.path.join(HERE, name), jobdir)
    os.chmod(os.path.join(jobdir, "run_job.sh"), 0o755)
    shutil.copy(cfg_file, os.path.join(jobdir, "config.yaml"))
    shutil.copy(cut_file, os.path.join(jobdir, "cuts.yaml"))

    env = cfg["lbconda_env"]
    write(os.path.join(jobdir, "skim.sub"), SKIM_SUB.format(
        jobdir=jobdir, env=env, cpus=job["cpus"], memory=2000 * job["cpus"],
        disk=int(cfg["disk_per_job_gb"] * 1024 * 1024), flavour=cfg["job_flavour"]))
    write(os.path.join(jobdir, "merge.sub"), MERGE_SUB.format(
        jobdir=jobdir, env=env, flavour=cfg["merge_flavour"]))

    nodes = [f"s{i}" for i in range(len(chunks))]
    lines = []
    for i, node in enumerate(nodes):
        lines += [f"JOB {node} {jobdir}/skim.sub", f'VARS {node} idx="{i}"', f"RETRY {node} 2"]
    lines += [f"JOB merge {jobdir}/merge.sub", "RETRY merge 2"]
    for b in range(0, len(nodes), 100):
        lines.append(f"PARENT {' '.join(nodes[b:b + 100])} CHILD merge")
    dag = os.path.join(jobdir, f"{cfg['name']}.dag")
    write(dag, "\n".join(lines) + "\n")
    return dag


def submit_one(config, args):
    """Monta e submete um config. Devolve o status pro resumo final (erro sai via fail)."""
    cfg_file = local_file(config)
    cfg = load_config(cfg_file)
    name = cfg["name"]
    out = eos_path(cfg["output_dir"]).rstrip("/")
    tmp = eos_path(cfg["tmp_dir"]).rstrip("/") if cfg["tmp_dir"] else f"{out}/_tmp_{name}"
    jobdir = os.path.join(HERE, "jobs", name)
    for path in (out, tmp):
        if not path.startswith("/eos/"):
            fail(f"output_dir/tmp_dir precisam estar no EOS (/eos/...): {path}")

    old_parts = sorted(glob.glob(f"{out}/{name}_part*.root*"))
    if old_parts:
        print(f"ja existe saida desse name, pulando (apague pra refazer):\n  " + "\n  ".join(old_parts))
        return "pulado (ja existe)"

    cut_file = local_file(cfg["cuts_yaml"])
    cut = load_cut(cut_file)
    print(f"buscando arquivos de {cfg['ap_path']} ...", flush=True)
    files = find_inputs(cfg)
    if args.max_files:
        files = files[:args.max_files]
    if not files:
        fail("nenhum arquivo de entrada")

    found = list_trees(files[0]) if cfg["trees"] is None or cfg["copy_trees"] is None else []
    trees = cfg["trees"] if cfg["trees"] is not None else [t for t in found if not is_copy_tree(t)]
    copy_trees = cfg["copy_trees"] if cfg["copy_trees"] is not None else [t for t in found if is_copy_tree(t)]
    copy_trees = [t for t in copy_trees if t not in trees]
    if not trees:
        fail("nenhuma arvore pra cortar (defina 'trees' no config)")
    test_cut(files, trees, cut)

    previous = os.path.exists(tmp) or os.path.exists(os.path.join(jobdir, f"{name}.dag.dagman.out"))
    if previous and not args.clean:
        fail(f"ja teve uma rodada com esse name ({tmp} ou {jobdir}).\n"
             f"confira com condor_q que nao tem nada rodando e use --clean pra apagar e comecar de novo")
    if args.clean and os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.rmtree(jobdir, ignore_errors=True)

    fpj = int(cfg["files_per_job"])
    chunks = [files[i:i + fpj] for i in range(0, len(files), fpj)]
    job = {
        "name": name,
        "trees": trees,
        "copy_trees": copy_trees,
        "cut": cut,
        "output_dir": out,
        "tmp_dir": tmp,
        "max_part_bytes": int(float(cfg["max_part_gb"]) * 1e9),
        "compression": int(cfg["compression"]),
        "cpus": int(cfg["cpus_per_job"]),
    }
    dag = build_jobdir(jobdir, cfg, cfg_file, cut_file, job, chunks)

    print(f"""
nome     : {name}
entrada  : {len(files)} arquivos -> {len(chunks)} jobs de skim ({fpj} arquivos/job) + 1 merge
cortadas : {', '.join(trees)}
inteiras : {', '.join(copy_trees) or '-'}
corte    : {cut}
saida    : {out}/{name}_partN.root (max {cfg['max_part_gb']} GB cada)
tmp      : {tmp}
job dir  : {jobdir}""")

    if args.dry_run:
        return "ok (dry-run, nao submetido)"
    os.makedirs(f"{tmp}/chunks", exist_ok=True)
    if subprocess.run(["condor_submit_dag", "-batch-name", name, dag], cwd=jobdir).returncode != 0:
        fail("condor_submit_dag falhou")
    print(f"log do DAG: tail -f {dag}.dagman.out")
    return "submetido"


def main():
    parser = argparse.ArgumentParser(description="Cortes loose em dados do AP via condor, saida em partes de ate 49 GB")
    parser.add_argument("configs", nargs="+", help="YAML(s) de comando (ver configs/)")
    parser.add_argument("--dry-run", action="store_true", help="monta e testa tudo, mas nao submete")
    parser.add_argument("--clean", action="store_true", help="apaga o tmp e a pasta do job de uma rodada anterior com o mesmo name")
    parser.add_argument("--max-files", type=int, default=0, help="usa so os N primeiros arquivos (teste)")
    args = parser.parse_args()

    status = {}
    for config in args.configs:
        print(f"\n{'=' * 90}\n{config}\n{'=' * 90}", flush=True)
        try:
            status[config] = submit_one(config, args)
        except (SystemExit, Exception) as e:
            print(e)
            status[config] = "ERRO (ver acima)"

    print(f"\n{'=' * 90}\nresumo")
    for config, st in status.items():
        print(f"  {st:28s} {config}")
    print("\nacompanhar: condor_q -dag -nobatch")
    if any(st.startswith("ERRO") for st in status.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
