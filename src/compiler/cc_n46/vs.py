"""vs.py [N]: last N lines of data/verify.jsonl, short"""
import json, sys, os
for l in open(os.path.dirname(os.path.abspath(__file__)) + "/data/verify.jsonl").read().split("\n")[-1 - int(sys.argv[1]):-1]:
    r = json.loads(l); v = r.get("var"); print(r["name"][-22:], (r.get("refused") or r.get("error", ""))[-230:] or f"exact {r.get('exact')} ctl {r.get('control')} clusters {r['clusters']} sc {r['sc']} est {r['est_fps']} t {r['t_all']}", {k: f"{a[0]}x{a[1][0]}G{a[1][1]}{'P' if b[0] else 'F'}{b[1][0]}" for k, (a, b) in v.items()} if v else "")
