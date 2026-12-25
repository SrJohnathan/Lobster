import array
import argparse
import math
import struct
from pathlib import Path

def read(path):
    data = Path(path).read_bytes()
    vocab, = struct.unpack_from("<I", data)
    stride = 4 + 4 * vocab
    assert len(data) == 4 + 100 * stride, (path, len(data), vocab)
    rows = []
    for step in range(100):
        start = 4 + step * stride
        token, = struct.unpack_from("<I", data, start)
        logits = array.array("f")
        logits.frombytes(data[start + 4:start + stride])
        if __import__("sys").byteorder != "little":
            logits.byteswap()
        rows.append((token, logits))
    return rows

def compare(name_a, a, name_b, b):
    different = [i for i in range(100) if a[i][0] != b[i][0]]
    first = different[0] if different else None
    print(f"{name_a} vs {name_b}: first={first}, unequal_positions={len(different)}")
    steps = [first] if first is not None else [0, 39, 49, 99]
    for step in steps:
        ta, x = a[step]
        tb, y = b[step]
        rr = aa = dot = err = max_abs = 0.0
        for u, v in zip(x, y):
            assert math.isfinite(u) and math.isfinite(v)
            rr += u*u
            aa += v*v
            dot += u*v
            err += (u-v)**2
            max_abs = max(max_abs, abs(u-v))
        print(f"  step={step+1} tokens={ta}/{tb} rel_l2={math.sqrt(err/max(rr,1e-30)):.6f}"
              f" cosine={dot/max(math.sqrt(rr*aa),1e-30):.8f} max_abs={max_abs:.6f}")
        print(f"  logits[{ta}]={x[ta]:.6f}/{y[ta]:.6f} logits[{tb}]={x[tb]:.6f}/{y[tb]:.6f}")
        top_x = sorted(range(len(x)), key=x.__getitem__, reverse=True)[:2]
        top_y = sorted(range(len(y)), key=y.__getitem__, reverse=True)[:2]
        print(f"  top2_a={[(t, round(x[t], 6)) for t in top_x]}")
        print(f"  top2_b={[(t, round(y[t], 6)) for t in top_y]}")
    if first is not None:
        print("  common prefix tokens:", [a[i][0] for i in range(first)])

parser = argparse.ArgumentParser(description="Compara dumps greedy de 100 passos Q8_0.")
parser.add_argument("old")
parser.add_argument("new")
parser.add_argument("llama")
args = parser.parse_args()
old = read(args.old)
new = read(args.new)
llama = read(args.llama)
compare("old", old, "new", new)
compare("old", old, "llama", llama)
compare("new", new, "llama", llama)
