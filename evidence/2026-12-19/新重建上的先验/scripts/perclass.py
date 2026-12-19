import json, sys
def m(v):
    xs = [v[k] for k in v if k.startswith("ap_0.") and k >= "ap_0.50" and v[k] is not None]
    return sum(xs) / len(xs) if xs else None
r = {}
for n in ["B", "s55", "s55-agnostic"]:
    d = json.load(open(n + ".json"))
    r[n] = {k: m(v) for k, v in d["small"]["per_class"].items()}
for k in r["B"]:
    if r["B"][k] is None:
        continue
    b, s, a = (100 * r[n][k] for n in ("B", "s55", "s55-agnostic"))
    print(f"{k:12s} B {b:5.2f}  s55 {s:5.2f}  diff {s-b:+5.2f}  agnostic {a:5.2f}")
