from hefw import *; import re
def strip(hef):
    h=type(hef)(); h.CopyFrom(hef); g=h.network_groups[0]
    for op in list(g.preliminary_config.operation)+[q for c in g.contexts for q in c.operations]: del op.actions[:]
    return h
for f in sys.argv[1:]:
    print("#####",f); print(re.sub(r"\n\s*","; ",str(strip(load(f)[0])))[:7000])
