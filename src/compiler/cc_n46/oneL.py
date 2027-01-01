from lib import *
for r in rows(refresh=False):
    if f"{r['probe']}/{r['name']}" in sys.argv[1:]: print(r["name"], base(r), r["inp"], r["out"], var_of(r), {hex(a): {i: hex(x) for i, x in enumerate(v) if x} for a, v in r["L"].items() if a in (0x8000, 0xa000)}, [b for b in r["buf"] if r["name"] in b])
