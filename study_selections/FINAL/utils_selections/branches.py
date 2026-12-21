"""Nomes de branches: o pipeline so usa os nomes CANONICOS das tuplas Run 3 (configs/branch_schemas.yaml explica a
origem)."""

import os
import re

import yaml

FINAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SCHEMAS = os.path.join(FINAL_DIR, "configs", "branch_schemas.yaml")

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_NOT_BRANCHES = {
    "abs", "fabs", "sqrt", "pow", "exp", "log", "log10", "min", "max", "std", "true", "false",
    "and", "or", "not", "double", "float", "int", "bool", "TMath", "Abs", "Sqrt", "Max", "Min",
}


def load_schemas(path=None):
    with open(path or DEFAULT_SCHEMAS) as f:
        return (yaml.safe_load(f) or {}).get("schemas") or {}


def schema_rules(name, path=None):
    schemas = load_schemas(path)
    if name not in schemas:
        raise KeyError(f"configs/branch_schemas.yaml: esquema {name!r} nao existe ({', '.join(schemas)})")
    return [(re.compile(pat), repl) for pat, repl in (schemas[name] or {}).get("rules") or []]


def canonical_aliases(file_columns, schema="run3", path=None):
    """{canonico: nome_no_arquivo} para as colunas do arquivo que casam com uma regra do esquema e cujo nome
    canonico ainda nao existe no arquivo."""
    rules = schema_rules(schema, path)
    cols = set(file_columns)
    first_rule = {}
    for col in cols:
        for i, (pat, _) in enumerate(rules):
            if pat.match(col):
                first_rule[col] = i
                break
    aliases = {}
    for col in sorted(first_rule, key=lambda c: (first_rule[c], c)):
        pat, repl = rules[first_rule[col]]
        canon = pat.sub(repl, col)
        if canon != col and canon not in cols and canon not in aliases:
            aliases[canon] = col
    return aliases


def apply_schema(rdf, schema="run3", path=None):
    """RDataFrame com os aliases canonicos do esquema. Devolve (rdf, {canonico: arquivo})."""
    if schema in (None, "run3"):
        return rdf, {}
    aliases = canonical_aliases([str(c) for c in rdf.GetColumnNames()], schema, path)
    for canon, col in aliases.items():
        rdf = rdf.Alias(canon, col)
    return rdf, aliases


def identifiers(expr):
    """Identificadores de uma expressao C++ que podem ser branches (sem funcoes/palavras-chave e sem os que sao
    seguidos de '(' -- chamadas de funcao)."""
    expr = str(expr)
    out = []
    for m in _IDENT_RE.finditer(expr):
        name = m.group(0)
        if name in _NOT_BRANCHES or name.isdigit():
            continue
        tail = expr[m.end():].lstrip()
        if tail.startswith("(") or tail.startswith("::"):
            continue
        if expr[:m.start()].rstrip().endswith("::"):
            continue
        out.append(name)
    return list(dict.fromkeys(out))


def columns(rdf):
    return {str(c) for c in rdf.GetColumnNames()}


def require(rdf_or_columns, needed, where):
    """Erro explicito com a lista do que falta (e de nomes parecidos que existem)."""
    cols = rdf_or_columns if isinstance(rdf_or_columns, (set, frozenset)) else columns(rdf_or_columns)
    missing = [b for b in dict.fromkeys(needed) if b not in cols]
    if missing:
        hints = []
        for b in missing[:10]:
            stem = re.sub(r"^(B|p[123])_", "", b)
            similar = sorted(c for c in cols if stem and stem in c)[:6]
            hints.append(f"    {b}: parecidos no arquivo -> {', '.join(similar) or '(nenhum)'}")
        raise KeyError(f"{where}: {len(missing)} branch(es) exigido(s) ausente(s): {missing}\n" + "\n".join(hints))
    return True
