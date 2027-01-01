from num import *
from lib import samples_of
seen=0
for e,q,I,O,r in samples_of("ew_add",1,1,False):
    P=par(r["probe"])[r["name"]]; z=r["L"][0xd000][4]==0
    if z or seen<3: seen+=1; print(r["probe"],z,{k:np.asarray(v).reshape(-1)[:3].tolist() for k,v in P.items() if k.split("/")[-1] in("kernel","mult_shift","zero_point_out","bias","input_factor","zero_point_in")}, [len(w) if w else 0 for w in r["WT"]],(r["WT"][0] or b"")[-16:].hex(), [len(x) if x else 0 for x in r["wblk"]], (r["wblk"][0] or b"")[-16:].hex() if r["wblk"] else "", [ [hex(x) for x in s if x] for s in r["SC"]])
