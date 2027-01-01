"""C++ engine against the Python reference and recorded chip outputs.
test_engine.py HVENGINE [MODEL.npz ...]                    default: the stored chip cases (needs neither chip nor compiler)
test_engine.py HVENGINE --hars LIST OUT.jsonl [COUNT]      folders with q.har: read each (needs the compiler), compare, one JSON line per net; COUNT nets, then stop
Models without recorded data get 2 random inputs over the whole integer range.  Exit code 1 on any difference."""
import glob, json, os, subprocess, sys, tempfile, time
import numpy as np
import export_plan as X

HERE = os.path.dirname(os.path.abspath(__file__))


def random_input(m):
    rng = np.random.default_rng(1)
    return {n: rng.integers(0, 2 ** m.quantize_input(n, np.zeros((1, 1, 1, 1)))[1], [2] + list(m.layers[n]["output_shapes"][0][1:])) for n in m.inputs}


def compare(exe, m, x, chip, tmp):
    """-> dict(status ok / FAIL / refused / no reference, why, py ms, cc ms, ops, values)"""
    P = [os.path.join(tmp, n) for n in ("m.hve", "i.bin", "o.bin")]
    try:
        t = time.time(); ref = m.run(x); t = time.time() - t
    except NotImplementedError as e:
        return {"status": "no reference", "why": str(e)[:300]}
    try:
        e = X.export(m, P[0])
    except NotImplementedError as err:
        return {"status": "refused", "why": str(err)[:300]}
    B = len(next(iter(x.values())))
    np.concatenate([x[n].transpose(0, 3, 1, 2).reshape(B, -1) for n, _ in e.inputs], 1).astype("<i4").tofile(P[1])
    r = subprocess.run([exe, *P, "3"], capture_output=True, text=True)
    why, values = r.stderr.strip() or ("" if r.returncode == 0 else f"exit {r.returncode}"), 0
    if not why:
        y, at = np.fromfile(P[2], "<i4").reshape(B, -1), 0
        for n, i in e.outputs:
            s = e.shape[i]; k = int(np.prod(s)); v = y[:, at:at + k].reshape((B,) + s); at += k; values += v.size
            v = v.transpose(0, 2, 3, 1) if v.ndim == 4 else v
            d = int((v.reshape(-1) != ref[n].reshape(-1)).sum()) if v.size == ref[n].size else -1
            if d: why += f" {n}: {d} of {v.size} differ from Python"
            if n in chip and not np.array_equal(v.reshape(chip[n].shape), chip[n]): why += f" {n}: differs from the CHIP"
    return {"status": "FAIL" if why else "ok", "why": why[:300], "py": t / B * 1e3, "cc": 0 if why else float(r.stdout.split()[2]), "ops": len(e.ops), "values": values}


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        if sys.argv[2:3] == ["--hars"]:
            sys.path.insert(0, os.path.join(HERE, "../../verify/tests"))
            sys.argv, (dirs, out, *n) = sys.argv[:1] + ["/dev/null", "none", "/dev/null"], sys.argv[3:]
            import coverage  # noqa: F401  (its import makes the simulator run inside this process: one start for many nets)
            from hailo_verify.core import get_model
            done = {json.loads(v)["dir"] for v in open(out)} if os.path.exists(out) else set()
            todo = [d for d in open(dirs).read().split() if d not in done]
            for d in todo[:int(n[0]) if n else None]:
                row = {"dir": d}
                try:
                    har = next(f"{d}/{h}" for h in ("q.har", "../q.har") if os.path.exists(f"{d}/{h}"))
                    m = get_model(har)
                    row.update(compare(exe, m, random_input(m), {}, tmp))
                except Exception as e:  # noqa: BLE001
                    row.update(status="not read", why=f"{type(e).__name__}: {str(e)[:200]}")
                open(out, "a").write(json.dumps(row) + "\n")
            print("DONE" if len(todo) <= (int(n[0]) if n else 10 ** 9) else "MORE")
            return 0
        rows = []
        for f in sys.argv[2:] or sorted(f for f in glob.glob(os.path.join(HERE, "../../verify/tests/cases/*.npz")) if not f.endswith(".io.npz")):
            m, io, chip = X.N.Model.load(f), f[:-4] + ".io.npz", {}
            if os.path.exists(io):
                z = np.load(io)
                x, chip = ({k[2:].replace("|", "/"): z[k].astype(np.int64) for k in z.files if k.startswith(c)} for c in ("x:", "c:"))
            else:
                x = random_input(m)
            r = compare(exe, m, x, chip, tmp); rows.append(r)
            print(f"{r['status']:12s} {os.path.basename(f)[:-4]:30s} Python {r.get('py', 0):8.2f} ms, C++ {r.get('cc', 0):8.3f} ms per sample{', chip' if chip else ''} {r['why']}", flush=True)
        bad = sum(r["status"] == "FAIL" for r in rows)
        print(f"{len(rows)} nets, {bad} differ")
        return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
