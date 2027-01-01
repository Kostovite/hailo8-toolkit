"""hnt.py NAME SEED OUT: image of an oracle probe at a new place, but header / actions / I-O / routing made by hefnew + ioblk (direct input form)"""
import reloc, hefnew, sys, struct; from reloc import *
from num import loadpar
def main(name, seed, out):
    keep = {}
    hefw_write = hefw.write; hefw.write = lambda raw, hef, bo, K, regs, o: keep.update(K=K, hef=hef); reloc.main(name, seed, out); hefw.write = hefw_write
    K = keep["K"]; assert len(K) == 1; c = next(iter(K)); (nm, _, w, U, ED, B, _), = samples(name); L = obs(name)["hn"]["layers"]; E = [e.layer_info for e in keep["hef"].network_groups[0].contexts[0].metadata.edge_layers]; I, O = E[0], E[1]
    f = lambda e: dict(name=e.name, shape=(e.edge_layer_base.height, e.edge_layer_base.width, e.edge_layer_base.features), scale=e.numeric_info.qp_scale, zp=e.numeric_info.qp_zp)
    K[c]["lcu"] = sorted(K[c]["lcu"].values()); hefnew.make(dict(name="m", inp=f(I), out=f(O), clusters=K, nets=[(("H", 0), [("C", c, min(U["IN"]))]), (("C", c, min(U["OUT"])), [("F",)])]), out)
if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
