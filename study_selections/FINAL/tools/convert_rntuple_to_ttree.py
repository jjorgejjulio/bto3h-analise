import sys
import uproot

src, dst = sys.argv[1], sys.argv[2]
tree = sys.argv[3] if len(sys.argv) > 3 else "BuToHHH_HLT2/DecayTree"

with uproot.open(src) as f:
    obj = f[tree]
    print(f"Lido: {type(obj).__name__}, {obj.num_entries} entradas")
    arrays = obj.arrays(library="np")

dropped = [k for k, v in arrays.items() if v.dtype == object]
arrays = {k: v for k, v in arrays.items() if v.dtype != object}
print("Descartadas:", dropped)

with uproot.recreate(dst) as out:
    out.mktree(tree, {k: v.dtype for k, v in arrays.items()})
    out[tree].extend(arrays)
print(f"Salvo (TTree): {dst}, {len(arrays)} colunas")
