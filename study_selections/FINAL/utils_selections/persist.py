"""Persistencia de datasets ROOT: UM Snapshot por dataset, gravado de forma atomica (arquivo temporario + os.replace
-- nunca fica um .root pela metade com o nome final), e sempre no MESMO loop de eventos das contagens ja
agendadas (RDataFrame e lazy."""

import os

from . import datasets


def enable_implicit_mt(paths_config=None):
    """ROOT.EnableImplicitMT com o numero de threads de resources.n_threads do paths.yaml (null = todas)."""
    import ROOT

    n = datasets.n_threads(paths_config)
    if n:
        ROOT.EnableImplicitMT(n)
    else:
        ROOT.EnableImplicitMT()


COMPRESSION = ("kLZMA", 4)   # o disco do servidor (/courses) e pequeno: LZMA no lugar do ZLIB-1 padrao do Snapshot


def snapshot_options(lazy=False):
    """RSnapshotOptions com a compressao do pipeline."""
    import ROOT

    o = ROOT.RDF.RSnapshotOptions()
    o.fLazy = lazy
    o.fCompressionAlgorithm = getattr(ROOT.RCompressionSetting.EAlgorithm, COMPRESSION[0])
    o.fCompressionLevel = COMPRESSION[1]
    return o


def verify_root(path, tree_name, n_expected):
    """Confere o arquivo recem-gravado (o ROOT so avisa quando a escrita falha, ex. disco cheio): abre, nao foi
    recuperado e tem as n_expected entradas. Senao apaga e levanta OSError."""
    import ROOT

    n_expected = int(n_expected)
    f = ROOT.TFile.Open(path)
    ok = bool(f) and not f.IsZombie() and not f.TestBit(ROOT.TFile.kRecovered)
    n = -1
    if ok:
        t = f.Get(tree_name)
        n = int(t.GetEntries()) if t else (0 if n_expected == 0 else -1)
    if f:
        f.Close()
    if not ok or n != n_expected:
        if os.path.exists(path):
            os.remove(path)
        raise OSError(f"{path}: gravacao incompleta ({n} de {n_expected} entradas) -- disco cheio?")


def snapshot_atomic(node, tree_name, out_path, columns=None):
    """Snapshot de `node` (todas as colunas, ou `columns`) em out_path."""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = out_path + ".tmp"
    n = node.Count()
    try:
        node.Snapshot(tree_name, tmp_path, columns if columns else "", snapshot_options())
        verify_root(tmp_path, tree_name, n.GetValue())
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    os.replace(tmp_path, out_path)
    return out_path


def snapshot_filtered(rdf, query, out_path, tree_name, columns=None):
    """rdf.Filter(query) gravado em out_path; devolve (n_before, n_after) contados no MESMO loop do Snapshot (antes
    eram 3 leituras do arquivo."""
    node = rdf.Filter(query) if query and str(query).strip() not in ("", "1") else rdf
    n_before = rdf.Count()
    n_after = node.Count()
    snapshot_atomic(node, tree_name, out_path, columns)
    return int(n_before.GetValue()), int(n_after.GetValue())
