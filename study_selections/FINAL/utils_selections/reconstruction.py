from . import branches
from . import channels as chreg
from . import masses
from . import pid_vars
from . import truth


def open_input(files, tree, schema="run3"):
    import ROOT

    if not files:
        raise FileNotFoundError(f"nenhum arquivo de entrada para a arvore {tree}")
    rdf = ROOT.RDataFrame(tree, list(files))
    rdf, aliases = branches.apply_schema(rdf, schema)
    return rdf, aliases


def reconstruct(rdf, channel, is_mc=False, truth_channel=None, truth_mode="ordered", truth_opts=None):
    """Devolve (no, passos) -- passos = [(rotulo, corte, no)] com o no de entrada e o no apos cada passo, pra
    contagem n_before/n_after.

    Ordem: truth matching (MC) -> conserto da ordem p1/p2 das massas nativas (MC) -> escolha do kaon nos canais
    assimetricos (assign_kaon: p1 <-> p2 quando o kaon de mesmo sinal esta em p2) -> massas de dois corpos refeitas dos
    momentos (recompute_two_body) -> variaveis de PID por traco (pid_vars) -> massa finita."""
    ch = chreg.get(channel)
    branches.require(rdf, masses.required_columns(ch.name), f"massas nativas de {ch.name}")
    node = rdf
    steps = [("RAW", None, node)]

    if is_mc:
        tch = chreg.get(truth_channel or ch.name)
        if tch.tree_group != ch.tree_group:
            raise ValueError(f"cross-feed {tch.name}->{ch.name}: arvores diferentes ({tch.tree_group} x {ch.tree_group})")
        expr = truth.truth_expression(tch.name, truth_mode, **(truth_opts or {}))
        branches.require(node, branches.identifiers(expr), f"truth matching {tch.name} ({truth_mode})")
        node = node.Filter(expr, f"MC_TRUTH_{tch.name}")
        steps.append(("MC_TRUTH", expr, node))
        node = repair_mc_mass_order(node, ch.name)
    node = assign_kaon(node, ch.name)
    node = recompute_two_body(node)
    node = pid_vars.define_pid_derived(node, ch.name)
    finite = f"std::isfinite({masses.channel_mass(ch.name)})"
    node = node.Filter(finite, "FINITE_MASS")
    steps.append(("FINITE_MASS", finite, node))
    return node, steps


KAON_FLAG = "KAON_IN_P2"


def is_asymmetric(channel):
    sp = chreg.get(channel).species
    return chreg.get(channel).tree_group == "hhh" and sp[0] != sp[1]


def assign_kaon(node, channel):
    """Canais assimetricos (KPIPI, KPIK): os dois tracos de mesmo sinal (p1, p2) sao um kaon e um pion, e a tupla guarda
    uma ordem so, que nao segue a especie (o kaon esta em p2 em ~metade do sinal). O kaon e o traco de mesmo sinal com
    MAIOR PID_K. Quando ele esta em p2, TODAS as branches p1_* <-> p2_* e cada massa nativa <-> a parceira p1 <-> p2
    (masses.swap12_partner: B_M_Kpipi <-> B_M_piKpi, B_M13_* <-> B_M23_*, ...) sao trocadas: dai em diante p1 e o kaon
    e todas as massas (3 e 2 corpos, hipotese do canal e de misID) sao as da atribuicao escolhida. A coluna KAON_IN_P2
    (1 = trocado) vai para os .root. Nos simetricos so define KAON_IN_P2 = 0."""
    if not is_asymmetric(channel):
        return node.Define(KAON_FLAG, "0")
    branches.require(node, ["p1_PID_K", "p2_PID_K"], f"escolha do kaon ({channel})")
    node = node.Define(KAON_FLAG, "(int)(p2_PID_K > p1_PID_K)")
    cols = branches.columns(node)
    pairs = [(c, "p2_" + c[3:]) for c in sorted(cols) if c.startswith("p1_") and "p2_" + c[3:] in cols]
    done = set()
    for a in sorted(c for c in cols if masses.is_native(c)):
        b = masses.swap12_partner(a)
        if b != a and a not in done and b in cols:
            done |= {a, b}
            pairs.append((a, b))
    for a, b in pairs:
        tmp = f"_kswap_{a}"
        node = node.Define(tmp, a)
        node = node.Redefine(a, f"{KAON_FLAG} ? {b} : {a}")
        node = node.Redefine(b, f"{KAON_FLAG} ? {tmp} : {b}")
    return node


MC_ORDER_TOL_MEV = 5.0
_M2BODY_DECLARED = False


def _declare_m2body():
    global _M2BODY_DECLARED
    if _M2BODY_DECLARED:
        return
    import ROOT
    ROOT.gInterpreter.Declare("""
    #ifndef BTOHHH_M2BODY
    #define BTOHHH_M2BODY
    inline double btohhh_m2body(double ax, double ay, double az, double bx, double by, double bz, double ma, double mb) {
      const double ea = std::sqrt(ax * ax + ay * ay + az * az + ma * ma), eb = std::sqrt(bx * bx + by * by + bz * bz + mb * mb);
      const double px = ax + bx, py = ay + by, pz = az + bz;
      const double m2 = (ea + eb) * (ea + eb) - px * px - py * py - pz * pz;
      return m2 > 0. ? std::sqrt(m2) : 0.;
    }
    #endif
    """)
    _M2BODY_DECLARED = True


def repair_mc_mass_order(node, channel, tol=MC_ORDER_TOL_MEV):
    """SO MC. Na tupla de MC, parte dos candidatos tem as massas NATIVAS calculadas com p1 e p2 na ordem TROCADA em
    relacao as branches p1_* / p2_* (o MC de KPIPI tinha B_M_Kpipi - massa dos momentos = -60 / +23 MeV nos quantis
    16/84%, e B_M_piKpi exatamente o espelho; no dado as duas batem com os momentos, +-2 MeV). Isso alarga a forma do
    sinal do MC dos canais com especies diferentes em p1, p2 (KPIPI, KPIK) e troca m13 <-> m23 nos outros.

    Deteccao: a massa nativa do par (1, 3) na hipotese do canal (ex. B_M13_Kpi) nao bate com a dos momentos de p1, p3
    (|diff| > tol) e bate com a dos momentos de p2, p3. Nesses candidatos cada massa nativa recebe o valor NATIVO da sua
    parceira p1 <-> p2 (masses.swap12_partner: B_M_Kpipi <-> B_M_piKpi, B_M13_* <-> B_M23_*, B_M12_xy <-> B_M12_yx).
    Nenhuma massa calculada entra no resultado: os momentos so decidem quais candidatos tem a ordem trocada."""
    _declare_m2body()
    ch = chreg.get(channel)
    sp = ch.species
    ref = masses.channel_pair_mass(ch.name, (1, 3))
    m1, m3 = chreg.MASS_MEV[sp[0]], chreg.MASS_MEV[sp[2]]
    mom = lambda i: ", ".join(f"p{i}_P{c}" for c in "XYZ")
    direct = f"btohhh_m2body({mom(1)}, {mom(3)}, {m1}, {m3})"
    swapped = f"btohhh_m2body({mom(2)}, {mom(3)}, {m1}, {m3})"
    branches.require(node, [ref] + [f"p{i}_P{c}" for i in (1, 2, 3) for c in "XYZ"], f"conserto da ordem das massas do MC ({ch.name})")
    flag = "_mc_p12_swapped"
    node = node.Define(flag, f"std::abs({ref} - {direct}) > {tol} && std::abs({ref} - {swapped}) < {tol}")
    cols = branches.columns(node)
    done = set()
    for a in sorted(c for c in cols if masses.is_native(c)):
        b = masses.swap12_partner(a)
        if b == a or a in done or b not in cols:
            continue
        done |= {a, b}
        node = node.Define(f"_orig12_{a}", a)
        node = node.Redefine(a, f"{flag} ? {b} : {a}")
        node = node.Redefine(b, f"{flag} ? _orig12_{a} : {b}")
    return node


def recompute_two_body(node):
    """As 12 massas de dois corpos B_M<ij>_<si><sj> (K/pi) refeitas dos momentos p<i>_PX/PY/PZ, com o mesmo nome: as
    branches nativas da tupla tem erro de ~1 MeV (rms) em relacao aos momentos e serrilham os fits do D0. Roda depois
    de assign_kaon (momentos e massas ja na atribuicao escolhida)."""
    _declare_m2body()
    cols = branches.columns(node)
    branches.require(node, [f"p{i}_P{c}" for i in (1, 2, 3) for c in "XYZ"], "massas de dois corpos dos momentos")
    mom = lambda i: ", ".join(f"p{i}_P{c}" for c in "XYZ")
    for name in masses.all_two_body():
        if name not in cols:
            continue
        (i, j), (a, b) = masses.parse(name)["pair"], masses.parse(name)["species"]
        node = node.Redefine(name, f"btohhh_m2body({mom(i)}, {mom(j)}, {chreg.MASS_MEV[a]}, {chreg.MASS_MEV[b]})")
    return node


def output_columns(node, aliases=None, exclude_prefix="_", keep=None):
    """Colunas a gravar num Snapshot: tudo menos as internas (quadrivetores) e, com esquema
    legado, os nomes ANTIGOS que tem alias canonico (o arquivo gravado so tem nomes canonicos). Com `keep`, as colunas
    com nome de branch da tupla (p<i>_*, B_*) so entram se casam com keep/PIPELINE_COLUMNS, mesmo redefinidas (a troca
    p1 <-> p2 do assign_kaon redefine todas as p1_*/p2_*)."""
    legacy = set((aliases or {}).values())
    cols = [c for c in branches.columns(node) if not c.startswith(exclude_prefix) and c not in legacy]
    if keep in (None, "all") or keep == ["all"]:
        return sorted(cols)
    import re
    pats = [re.compile(k) for k in list(keep) + list(PIPELINE_COLUMNS)]
    defined = {str(c) for c in node.GetDefinedColumnNames()} - set(aliases or {})
    tuple_like = re.compile(r"^(p[123]|B)_")
    return sorted(c for c in cols if (c in defined and not tuple_like.match(c)) or any(p.match(c) for p in pats))


PIPELINE_COLUMNS = (
    r"^B_M(12|13|23)?_(pi|K|p)+$",          # massas NATIVAS (masses.py): sempre vao para os .root gravados
    r"^P[123]_PID_(KPI|PIK)$", r"^KAON_IN_P2$",
    r"^sample_id$",
)
