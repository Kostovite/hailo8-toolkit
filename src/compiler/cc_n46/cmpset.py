"""cmpset.py A:B ... : run HEF pairs on the chip, compare outputs; prints name equal%"""
from runhef import *
def cmpset(pairs):
    fs = []; [fs.extend(p) for p in pairs]; R = {}
    for i in range(0, len(fs), 12): R.update(run(fs[i:i + 12]))
    out = {}
    for a, b in pairs:
        x, y = R[a], R[b]; out[b] = (("ORACLE FAILED " + x[:60]) if isinstance(x, str) else ("FAILED " + y[:90]) if isinstance(y, str) else 100 * float(np.mean(np.concatenate([v.reshape(-1) for v in x.values()]) == np.concatenate([v.reshape(-1) for v in y.values()])))) 
    return out
if __name__ == "__main__":
    for k, v in cmpset([a.split(":") for a in A]).items(): print(os.path.basename(k), v)
