"""Roda dentro dos jobs do condor (chamado pelo run_job.sh): skim de um grupo de arquivos ou merge das parts."""
import json
import os
import re
import subprocess
import sys
import time

import ROOT

ROOT.gROOT.SetBatch(True)

ALGORITHMS = {1: "kZLIB", 2: "kLZMA", 4: "kLZ4", 5: "kZSTD"}


def eos_server(path):
    """/eos/<instancia>/... -> eos<instancia>.cern.ch (/eos/user -> eosuser, /eos/lhcb -> eoslhcb)."""
    parts = path.split("/")
    if len(parts) < 3 or parts[1] != "eos" or not parts[2]:
        raise ValueError(f"caminho fora do EOS: {path}")
    return f"eos{parts[2]}.cern.ch"


def xrd_url(path):
    """/eos/... -> root://eos<instancia>.cern.ch//eos/... (URL root:// passa direto)."""
    return path if path.startswith("root://") else f"root://{eos_server(path)}/{path}"


def run(cmd, tries=3):
    """Roda xrdcp/xrdfs; o EOS as vezes falha de forma transitoria, entao tenta de novo."""
    for attempt in range(1, tries + 1):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return res
        print(f"[aviso] tentativa {attempt}/{tries} falhou: {' '.join(cmd)}\n{res.stderr.strip()}", flush=True)
        if attempt < tries:
            time.sleep(15 * attempt)
    raise RuntimeError(f"comando falhou: {' '.join(cmd)}")


def eos_exists(path):
    return subprocess.run(["xrdfs", eos_server(path), "stat", path], capture_output=True).returncode == 0


def eos_ls(path):
    out = run(["xrdfs", eos_server(path), "ls", path]).stdout
    return sorted(line.strip() for line in out.splitlines() if line.strip())


def eos_put(local, path):
    run(["xrdcp", "--force", "--path", "--nopbar", local, xrd_url(path)])


def eos_get(path, local):
    run(["xrdcp", "--force", "--nopbar", xrd_url(path), local])


def eos_rm(path):
    run(["xrdfs", eos_server(path), "rm", path])


def eos_rmdir(path):
    run(["xrdfs", eos_server(path), "rmdir", path])


def eos_mv(src, dst):
    run(["xrdfs", eos_server(src), "mv", src, dst])


def snapshot_options(compression, mode):
    opts = ROOT.RDF.RSnapshotOptions()
    opts.fMode = mode
    opts.fLazy = True
    algorithm, level = divmod(int(compression), 100)
    opts.fCompressionAlgorithm = getattr(ROOT.RCompressionSetting.EAlgorithm, ALGORITHMS[algorithm])
    opts.fCompressionLevel = level
    return opts


def skim(job, idx):
    with open(f"job_{idx}.txt") as f:
        files = [line.strip() for line in f if line.strip()]
    if job["cpus"] > 1:
        ROOT.EnableImplicitMT(job["cpus"])

    os.makedirs("work", exist_ok=True)
    local = os.path.join("work", "chunk.root")
    all_trees = [(t, True) for t in job["trees"]] + [(t, False) for t in job["copy_trees"]]
    totals = {t: [0, 0] for t, _ in all_trees}

    print(f"job {idx}: {len(files)} arquivos, ROOT {ROOT.gROOT.GetVersion()}", flush=True)
    for j, url in enumerate(files):
        t0 = time.time()
        f = ROOT.TFile.Open(url)
        if not f or f.IsZombie():
            raise RuntimeError(f"nao consegui abrir {url}")
        trees = [(t, apply_cut) for t, apply_cut in all_trees if f.Get(t)]
        f.Close()

        counts = []
        for k, (tree, apply_cut) in enumerate(trees):
            df = ROOT.RDataFrame(tree, url)
            n_in = df.Count()
            sel = df.Filter(job["cut"], "loose") if apply_cut else df
            n_out = sel.Count() if apply_cut else n_in
            snap = sel.Snapshot(tree, local, "", snapshot_options(job["compression"], "RECREATE" if k == 0 else "UPDATE"))
            counts.append((tree, n_in.GetValue(), n_out.GetValue()))

        if sum(n_out for _, _, n_out in counts) > 0:
            eos_put(local, f"{job['tmp_dir']}/chunks/job{idx:05d}_f{j:03d}.root")
        if os.path.exists(local):
            os.remove(local)

        for tree, n_in, n_out in counts:
            totals[tree][0] += n_in
            totals[tree][1] += n_out
        desc = "  ".join(f"{t}: {n_in} -> {n_out}" for t, n_in, n_out in counts) or "[aviso] nenhuma arvore do config"
        print(f"[{j + 1}/{len(files)}] {os.path.basename(url)}  {desc}  ({time.time() - t0:.0f} s)", flush=True)

    for tree, (n_in, n_out) in totals.items():
        eff = 100. * n_out / n_in if n_in else 0.
        print(f"total {tree}: {n_in} -> {n_out} ({eff:.1f}%)")


def make_plan(job):
    """Le tamanho e numero de eventos de cada chunk e agrupa em ordem ate max_part_bytes."""
    chunks = [p for p in eos_ls(f"{job['tmp_dir']}/chunks") if p.endswith(".root")]
    print(f"{len(chunks)} chunks em {job['tmp_dir']}/chunks", flush=True)
    parts, current, size = [], [], 0
    for path in chunks:
        f = ROOT.TFile.Open(xrd_url(path))
        if not f or f.IsZombie():
            raise RuntimeError(f"chunk ilegivel: {path}")
        entries = {t: int(f.Get(t).GetEntries()) for t in job["trees"] + job["copy_trees"] if f.Get(t)}
        chunk = {"path": path, "size": int(f.GetSize()), "entries": entries}
        f.Close()
        if current and size + chunk["size"] > job["max_part_bytes"]:
            parts.append(current)
            current, size = [], 0
        current.append(chunk)
        size += chunk["size"]
    if current:
        parts.append(current)
    return parts


def check_part(path, chunks, trees, max_bytes):
    """Confere se a part tem exatamente os eventos dos chunks dela, arvore por arvore."""
    f = ROOT.TFile.Open(xrd_url(path))
    if not f or f.IsZombie():
        raise RuntimeError(f"part ilegivel: {path}")
    for t in trees:
        expected = sum(c["entries"].get(t, 0) for c in chunks)
        obj = f.Get(t)
        got = int(obj.GetEntries()) if obj else 0
        if got != expected:
            raise RuntimeError(f"{path}: {t} tem {got} eventos, esperado {expected}")
        print(f"    {t}: {got} eventos")
    size = f.GetSize()
    f.Close()
    print(f"    tamanho: {size / 1e9:.2f} GB")
    if size > max_bytes:
        print(f"[aviso] part passou de {max_bytes / 1e9:.0f} GB (um chunk sozinho ja era maior?)")


def wait_and_check(path, chunks, trees, max_bytes, minutes=30):
    """O EOS pode levar minutos para terminar de gravar uma part depois do hadd: tenta de novo a cada minuto."""
    for attempt in range(1, minutes + 1):
        try:
            return check_part(path, chunks, trees, max_bytes)
        except (OSError, RuntimeError) as e:
            if attempt == minutes:
                raise
            print(f"    EOS ainda gravando ({e}); nova tentativa em 1 min", flush=True)
            time.sleep(60)


def existing_parts(job):
    """Numeros N das <name>_partN.root que ja estao no output_dir."""
    pattern = re.compile(rf"/{re.escape(job['name'])}_part(\d+)\.root$")
    return [int(m.group(1)) for p in eos_ls(job["output_dir"]) if (m := pattern.search(p))]


def merge(job):
    name, out, tmp = job["name"], job["output_dir"], job["tmp_dir"]
    trees = job["trees"] + job["copy_trees"]
    plan_path = f"{tmp}/merge_plan.json"
    if eos_exists(plan_path):
        eos_get(plan_path, "merge_plan.json")
        with open("merge_plan.json") as f:
            plan = json.load(f)
        print(f"plano de merge recuperado de {plan_path} (retry)")
        if isinstance(plan, list):
            plan = {"first": 1, "parts": plan}
    else:
        plan = {"first": max(existing_parts(job), default=0) + 1, "parts": make_plan(job)}
        with open("merge_plan.json", "w") as f:
            json.dump(plan, f, indent=1)
        eos_put("merge_plan.json", plan_path)

    parts, first = plan["parts"], plan["first"]
    if not parts:
        print("nenhum evento passou nos cortes: nada para juntar")
    for k, chunks in enumerate(parts, first):
        final = f"{out}/{name}_part{k}.root"
        partial = final + ".tmp"
        size_gb = sum(c["size"] for c in chunks) / 1e9
        print(f"\npart{k}/{first + len(parts) - 1}: {len(chunks)} chunks, ~{size_gb:.2f} GB -> {final}", flush=True)
        if eos_exists(final):
            print("    ja existe (retry): conferindo")
            check_part(final, chunks, trees, job["max_part_bytes"])
        else:
            cmd = ["hadd", "-ff", xrd_url(partial)] + [xrd_url(c["path"]) for c in chunks]
            if subprocess.run(cmd).returncode != 0:
                raise RuntimeError(f"hadd falhou na part{k}")
            wait_and_check(partial, chunks, trees, job["max_part_bytes"])
            eos_mv(partial, final)
        if eos_exists(partial):
            eos_rm(partial)
        for c in chunks:
            if eos_exists(c["path"]):
                eos_rm(c["path"])

    eos_rm(plan_path)
    eos_rmdir(f"{tmp}/chunks")
    eos_rmdir(tmp)
    print(f"\npronto: {len(parts)} part(s) de {name} em {out}")


def main():
    with open("job.json") as f:
        job = json.load(f)
    if sys.argv[1:2] == ["skim"]:
        skim(job, int(sys.argv[2]))
    elif sys.argv[1:2] == ["merge"]:
        merge(job)
    else:
        sys.exit("uso: python skim.py skim <idx> | merge")


if __name__ == "__main__":
    main()
