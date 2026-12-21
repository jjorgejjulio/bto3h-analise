"""Troca os nomes ANTIGOS das massas (calculadas pelo pipeline) pelos NATIVOS da tupla, em arquivos de texto
(.yaml, .ipynb, .py, .md) -- configs, notebooks, scripts proprios.

    B_M_<CH>             B_M_KPIPI          -> B_M_Kpipi         (3 corpos, hipotese do canal)
    B_M_<CH>_<HIP>       B_M_PIPIPI_PIKPI   -> B_M_piKpi         (3 corpos, outra hipotese)
    B_M<ij>_<CH>         B_M23_KPIPI        -> B_M23_pipi        (2 corpos, hipotese do canal)
    B_M<ij>_<CH>_<HIP>   B_M13_KKK_PIPIK    -> B_M13_piK         (2 corpos: so as especies do par contam)
    sufixos _GEV e _SYM sao mantidos        B_M_KPIPI_GEV -> B_M_Kpipi_GEV, B_M13_KKK_SYM -> B_M13_KK_SYM

Nomes montados em f-string/template (ex. f"B_M_{ch}") NAO sao trocados: o script lista essas linhas para ajuste
manual (use utils_selections/masses.py: masses.channel_mass(ch), masses.two_body(pair, especies)).

    python tools/migrate_mass_names.py arquivo1 arquivo2 ...        # mostra o que mudaria (nao grava)
    python tools/migrate_mass_names.py --write arquivo1 arquivo2    # grava (so se algo mudou)
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils_selections import channels as chreg  # noqa: E402
from utils_selections import masses  # noqa: E402

OLD_RE = re.compile(
    r"B_M(?P<pair>12|13|23)?_(?P<ch>KKK|KPIPI|KPIK|PIPIPI|PPK|PPPI)"
    r"(?:_(?P<hyp>(?:PI|K|P){3}))?(?P<tail>_SYM|_GEV)?(?![A-Za-z0-9])")
TEMPLATE_RE = re.compile(r"B_M(?:12|13|23)?_\{|B_M(?:12|13|23)?_%s|B_M(?:12|13|23)?_\"\s*\+")


def convert(match):
    ch = chreg.get(match.group("ch"))
    hyp = masses.species_tuple(match.group("hyp")) if match.group("hyp") else ch.species
    tail = match.group("tail") or ""
    if match.group("pair"):
        pair = masses.PAIRS[match.group("pair")]
        return masses.two_body(pair, tuple(hyp[k - 1] for k in pair)) + tail
    return masses.three_body(hyp) + tail


def migrate_text(text):
    return OLD_RE.sub(convert, text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--write", action="store_true", help="grava os arquivos (sem isto so mostra)")
    a = p.parse_args()
    for path in a.files:
        with open(path, encoding="utf-8") as f:
            old = f.read()
        new = migrate_text(old)
        n = len(OLD_RE.findall(old))
        manual = [i + 1 for i, line in enumerate(old.splitlines()) if TEMPLATE_RE.search(line)]
        print(f"{path}: {n} nome(s) trocado(s)" + (f" | AJUSTAR NA MAO (nome montado), linhas: {manual}" if manual else ""))
        if a.write and new != old:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new)


if __name__ == "__main__":
    main()
