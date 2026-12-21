"""Registro UNICO dos seis canais da analise."""

from dataclasses import dataclass

CHANNEL_ORDER = ("KKK", "KPIPI", "KPIK", "PIPIPI", "PPK", "PPPI")

MASS_MEV = {"K": 493.677, "PI": 139.57039, "P": 938.272088}
PDG_ID = {"K": 321, "PI": 211, "P": 2212}
B_PLUS_PDG_ID = 521
B_MASS_MEV = 5279.34
D0_MASS_MEV = 1864.84

TREE_GROUP_HYPOTHESIS = {"hhh": ("K", "K", "K"), "pph": ("P", "P", "K")}

LATEX_SPECIES = {"K": "K", "PI": r"\pi", "P": "p"}


@dataclass(frozen=True)
class Channel:
    name: str
    family: str
    species: tuple
    charges: tuple
    tree_group: str
    veto_allowed: bool
    decay_latex: str

    @property
    def masses_mev(self):
        return tuple(MASS_MEV[s] for s in self.species)

    @property
    def native(self):
        """True se o canal e a hipotese em que a propria arvore foi reconstruida."""
        return self.species == TREE_GROUP_HYPOTHESIS[self.tree_group]

    @property
    def identical_pairs(self):
        """Pares de posicoes com particulas IDENTICAS (mesma especie e mesma carga)."""
        out = []
        for i in range(3):
            for j in range(i + 1, 3):
                if self.species[i] == self.species[j] and self.charges[i] == self.charges[j]:
                    out.append((i + 1, j + 1))
        return tuple(out)

    @property
    def same_sign_ambiguous_pair(self):
        """Par de posicoes de mesmo sinal com especies DIFERENTES (so o truth matching 'physical' do cross-feed usa)."""
        if self.tree_group != "hhh":
            return None
        if self.charges[0] == self.charges[1] and self.species[0] != self.species[1]:
            return (1, 2)
        return None

    def mass_label(self, pair=(1, 2, 3)):
        parts = []
        for k in pair:
            s, q = self.species[k - 1], self.charges[k - 1]
            if s == "P":
                parts.append("p" if q > 0 else r"\bar{p}")
            else:
                parts.append(LATEX_SPECIES[s] + (r"^{\pm}" if q > 0 else r"^{\mp}"))
        return "$m(" + "".join(parts) + ")$"


def _hhh(name, species, latex):
    return Channel(name, "HHH", species, (+1, +1, -1), "hhh", True, latex)


def _pph(name, species, latex):
    return Channel(name, "PPH", species, (+1, -1, +1), "pph", False, latex)


CHANNELS = {
    "KKK":    _hhh("KKK", ("K", "K", "K"), r"$B^{\pm} \rightarrow K^{\pm}K^{\pm}K^{\mp}$"),
    "KPIPI":  _hhh("KPIPI", ("K", "PI", "PI"), r"$B^{\pm} \rightarrow K^{\pm}\pi^{\pm}\pi^{\mp}$"),
    "KPIK":   _hhh("KPIK", ("K", "PI", "K"), r"$B^{\pm} \rightarrow K^{\pm}\pi^{\pm}K^{\mp}$"),
    "PIPIPI": _hhh("PIPIPI", ("PI", "PI", "PI"), r"$B^{\pm} \rightarrow \pi^{\pm}\pi^{\pm}\pi^{\mp}$"),
    "PPK":    _pph("PPK", ("P", "P", "K"), r"$B^{\pm} \rightarrow p\bar{p}K^{\pm}$"),
    "PPPI":   _pph("PPPI", ("P", "P", "PI"), r"$B^{\pm} \rightarrow p\bar{p}\pi^{\pm}$"),
}
assert tuple(CHANNELS) == CHANNEL_ORDER


def get(name):
    try:
        return CHANNELS[str(name).upper()]
    except KeyError:
        raise KeyError(f"canal desconhecido {name!r} (canais: {', '.join(CHANNEL_ORDER)})") from None


def ordered(names):
    """Os canais de `names` na ordem obrigatoria (nomes desconhecidos sao erro)."""
    wanted = {get(n).name for n in names}
    return [c for c in CHANNEL_ORDER if c in wanted]


def family_channels(family):
    return [c for c in CHANNEL_ORDER if CHANNELS[c].family == family]


def assert_veto_allowed(channel, what="veto"):
    """Erro explicito se alguem tentar configurar/rodar veto num canal PPH."""
    ch = get(channel)
    if not ch.veto_allowed:
        raise ValueError(f"{what}: canal {ch.name} (familia {ch.family}) nao admite veto -- "
                         f"vetos estao proibidos para PPK/PPPI.")
    return ch
