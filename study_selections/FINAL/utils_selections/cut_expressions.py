"""Cortes candidatos (YAML no formato "cuts"."""

import re

from .branches import identifiers

_AND_RE = re.compile(r"\band\b")
_OR_RE = re.compile(r"\bor\b")


def _logic(expr):
    """'and'/'or' (como palavras) -> '&&'/'||'. Nao toca em nomes que contem essas letras."""
    return _OR_RE.sub("||", _AND_RE.sub("&&", expr))


def flatten_cuts(cuts_config):
    """{variavel: bloco com 'cuts'} na ORDEM do YAML (desce em blocos aninhados, ex."""
    flat = {}

    def rec(d):
        if not isinstance(d, dict):
            return
        for k, v in d.items():
            if isinstance(v, dict) and "cuts" in v:
                flat[k] = v
            elif isinstance(v, dict):
                rec(v)

    rec(cuts_config)
    return flat


def define_derived(node, flat_cuts):
    """Variaveis DERIVADAS do YAML de cortes: uma entrada com "expr" (expressao C++ do RDataFrame sobre branches que
    ja existem) vira coluna via Define, sem precisar existir na ntupla."""
    cols = {str(c) for c in node.GetColumnNames()}
    for var, config in flat_cuts.items():
        expr = config.get("expr")
        if expr and var not in cols:
            node = node.Define(var, f"(double)({expr})")
            cols.add(var)
    return node


def labelled_cuts(var_config):
    """(label, expressao) de cada corte de uma variavel."""
    test_counter = 1
    for cut_item in var_config.get("cuts") or []:
        if not cut_item:
            continue
        if isinstance(cut_item, str) or len(cut_item) < 2:
            raise ValueError(
                f"corte mal formado {cut_item!r}: cada item de 'cuts' e "
                f"['<expressao>', <true/false>, <ROTULO opcional>], ex: ['> 0.05', true, RUN3]. "
                f"Pra so plotar a distribuicao, sem corte: cuts: []")
        cut_expr, is_run3 = cut_item[0], cut_item[1]
        label = cut_item[2] if len(cut_item) > 2 and isinstance(cut_item[2], str) else None
        if label is None:
            label = "RUN3" if is_run3 else f"Test {test_counter}"
            if not is_run3:
                test_counter += 1
        yield label, cut_expr


def cut_to_cpp(var, cut_expr, available_columns, strict=True):
    """Expressao C++ (entre parenteses) do corte `cut_expr` da variavel `var`."""
    cols = available_columns
    cut_val = _logic(str(cut_expr).strip())

    full_expression = "abs(" in cut_val or "std::" in cut_val or var not in cols
    if full_expression:
        ids = identifiers(cut_val)
        missing = [i for i in ids if i not in cols]
        if not ids or missing:
            msg = (f"corte '{cut_expr}' da variavel '{var}': " +
                   (f"colunas ausentes {missing}" if ids else f"'{var}' nao e coluna e o corte nao e uma expressao"))
            if strict:
                raise KeyError(msg)
            print(f"[WARNING] {msg} -- corte NAO aplicado (strict=False).")
            return None
        return f"({cut_val})"

    if cut_val.startswith("<") or cut_val.startswith(">") or cut_val.startswith("="):
        condicoes = []
        for parte in cut_val.split("&&"):
            p = parte.strip()
            condicoes.append(p if p.startswith(var) else f"{var} {p}")
        cut_val = " && ".join(f"({c})" for c in condicoes)
    elif not any(op in cut_val for op in ["<", ">", "!=", "=="]):
        cut_val = f"{var} == {cut_val}"
    elif not cut_val.startswith(var):
        cut_val = f"{var} {cut_val}"
    return f"({cut_val})"


def _strip_outer_parens(s):
    """'((a > 1))' -> 'a > 1'; '(a) > (b)' fica igual (os parenteses de fora nao envolvem tudo)."""
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        for k, ch in enumerate(s):
            depth += 1 if ch == "(" else -1 if ch == ")" else 0
            if depth == 0 and k < len(s) - 1:
                return s
        s = s[1:-1].strip()
    return s


def split_top_level(expr, op):
    """Termos de `expr` separados por `op` ('&&' ou '||') FORA de parenteses."""
    parts, depth, cur, i = [], 0, "", 0
    while i < len(expr):
        if expr[i] in "()":
            depth += 1 if expr[i] == "(" else -1
        if depth == 0 and expr.startswith(op, i):
            parts.append(cur.strip())
            cur, i = "", i + len(op)
            continue
        cur += expr[i]
        i += 1
    parts.append(cur.strip())
    return [p for p in parts if p]


def tidy_expression(expr):
    """Mesma expressao, sem os parenteses que nao mudam nada: '((a > 1) && (a < 2))' -> 'a > 1 && a < 2' e
    '(x == 1) || (y == 1)' -> 'x == 1 || y == 1'. So tira os parenteses de termos sem && / || dentro."""
    expr = _strip_outer_parens(_logic(str(expr)))
    for op in ("&&", "||"):
        terms = split_top_level(expr, op)
        if len(terms) > 1:
            other = "||" if op == "&&" else "&&"
            if any(split_top_level(t, other) != [t] for t in terms):
                return expr
            out = []
            for t in terms:
                inner = _strip_outer_parens(t)
                simple = len(split_top_level(inner, "&&")) == 1 and len(split_top_level(inner, "||")) == 1
                out.append(inner if simple else t)
            return f" {op} ".join(out)
    return expr


_BOOLEAN_OPS = ("==", "!=", "<", ">", "&&", "||")


def applied_expression(var, var_config, cut_expr, available_columns):
    """O corte como ele e APLICADO, com os nomes das branches da ntupla: uma variavel derivada (bloco com 'expr') e
    trocada pela propria expressao, e o '== 1' de uma expressao booleana vira a propria expressao
    (VETO_HLT1_OR == 1 -> Hlt1TrackMVADecision == 1 || Hlt1TwoTrackMVADecision == 1)."""
    q = cut_to_cpp(var, cut_expr, available_columns, strict=False)
    if q is None:
        return None
    expr = (var_config or {}).get("expr")
    if not expr:
        return tidy_expression(q)
    if re.sub(r"\s+", "", _logic(str(cut_expr))) in ("==1", "!=0", ">0.5") and any(o in expr for o in _BOOLEAN_OPS):
        return tidy_expression(expr)
    return tidy_expression(re.sub(rf"\b{re.escape(var)}\b", f"({expr})", q))


def expression_variables(expr):
    """Branches (identificadores) de uma expressao de corte, na ordem em que aparecem."""
    return identifiers(_logic(str(expr or "")))


def run3_expression(flat_cuts, target_columns):
    """AND dos cortes com label 'RUN3' (o primeiro RUN3 de cada variavel), traduzidos pras colunas de
    `target_columns` (a amostra em que o corte vai ser aplicado)."""
    filtros = []
    for var, config in flat_cuts.items():
        expr = next((e for label, e in labelled_cuts(config) if label == "RUN3"), None)
        if expr is None:
            continue
        filtros.append(cut_to_cpp(var, expr, target_columns))
    return " && ".join(filtros)


def required_columns(flat_cuts):
    """Branches que um bloco de cortes exige da arvore (variaveis sem 'expr' + identificadores das expressoes 'expr'
    e dos cortes em formato de expressao completa)."""
    need = []
    for var, config in flat_cuts.items():
        if config.get("expr"):
            need += identifiers(config["expr"])
            continue
        need.append(var)
        for _, e in labelled_cuts(config):
            if "abs(" in str(e) or "std::" in str(e):
                need += [i for i in identifiers(_logic(str(e))) if i != var]
    return list(dict.fromkeys(need))
