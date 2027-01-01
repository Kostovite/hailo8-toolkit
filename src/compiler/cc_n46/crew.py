"""crew.py: run(f, A, n) = f(a) for every a of A, in order, every job in a forked process of its own, at most n at a time.
multiprocessing.Pool replaces a helper that was killed (out of memory: exit code -9) but never repeats its job: the caller waits for ever (invres_m_mix 4.9 h, RULES 279). Here a lost job is noticed, named and repeated, the last time with nobody beside it.
A new job waits while less than ROOM GB of memory are free and others still run."""
import multiprocessing as mp, multiprocessing.connection as mc, os, pickle, sys, time
ROOM = float(os.environ.get("OWN_ROOM", 14)); TRIES = 3
class Lost(RuntimeError): pass
def free():
    try: return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1048576
    except (OSError, StopIteration): return 1e9
def _job(f, a, w):
    try: v = True, f(a)
    except BaseException as e: v = False, e
    try: b = pickle.dumps(v)
    except Exception as e: b = pickle.dumps((False, RuntimeError(f"{type(v[1]).__name__}: {v[1]}"[:300] if not v[0] else f"answer cannot be sent: {e}"[:300])))
    w.send_bytes(b); w.close()
def run(f, A, n, log=lambda *a: print(*a, file=sys.stderr, flush=True)):
    X = mp.get_context("fork"); A = list(A); todo = list(range(len(A))); done = {}; live = {}; lost = dict.fromkeys(todo, 0); out = 0
    try:
        while out < len(A):
            while todo and len(live) < max(1, n) and (not live or free() > ROOM and not lost[todo[0]] and not any(lost[i] for i, _ in live.values())):
                i = todo.pop(0); r, w = X.Pipe(False); p = X.Process(target=_job, args=(f, A[i], w), daemon=True); p.start(); w.close(); live[r] = i, p
            for r in mc.wait(list(live), 2):
                i, p = live.pop(r)
                try: done[i] = pickle.loads(r.recv_bytes())
                except EOFError:
                    p.join(); lost[i] += 1; log(f"helper for job {i} disappeared (exit code {p.exitcode}, {free():.0f} GB free), time {lost[i]}")
                    if lost[i] < TRIES: todo.append(i)
                    else: done[i] = False, Lost(f"helper disappeared {TRIES} times (exit code {p.exitcode})")
                r.close(); p.join()
            while out in done:
                ok, v = done.pop(out); out += 1
                if not ok: raise v
                yield v
    finally:
        for r, (i, p) in live.items(): p.kill(); p.join(); r.close()
if __name__ == "__main__":
    import signal; T = "/dev/shm/hailo_swarm/lab/hyb/crew_"
    def f(a):
        k, how = a
        if how == "once" and not os.path.exists(T + str(k)): open(T + str(k), "w").close(); os.kill(os.getpid(), signal.SIGKILL)
        if how == "always": os._exit(71)
        if how == "err": raise ValueError("own error")
        time.sleep(.3 if k % 2 else .05); return k * k
    [os.path.exists(T + str(k)) and os.remove(T + str(k)) for k in range(9)]; q = lambda *a: None
    assert list(run(f, [(k, "") for k in range(9)], 4)) == [k * k for k in range(9)]; print("order ok")
    assert list(run(f, [(k, "once" if k in (2, 5) else "") for k in range(9)], 4)) == [k * k for k in range(9)]; print("killed helpers repeated ok")
    for how, E in (("always", Lost), ("err", ValueError)):
        try: list(run(f, [(0, ""), (1, how), (2, "")], 2, q)); print("BAD")
        except E as e: print("ok:", how, "->", e)
    g = run(f, [(k, "") for k in range(9)], 4); next(g); g.close(); print("stopped early, children left:", len(mp.active_children()))
