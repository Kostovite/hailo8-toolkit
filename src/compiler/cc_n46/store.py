"""store.py: answers that only depend on their question, shared by all processes of a compile and kept for the next compile (append-only text files).
The file name holds a fingerprint of the compiler (all sources, the learned tables) and of every setting it reads, so another version or setting never sees old answers.
OWN_MEMO_DIR = folder (default ~/.cache/owncc), empty = off.  Line: key, length of the text, text; damaged lines are passed over"""
import os, re, glob, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__)); DIR = os.environ.get("OWN_MEMO_DIR", os.path.expanduser("~/.cache/owncc")); CAP = 64 << 20
PASS = {"OWN_TMP", "TMPDIR", "OWN_JOBS", "OWN_PLACE", "OWN_DEVS", "DEV", "OWN_MEMO_DIR", "OWN_FASTMEMO", "WCOL_LOG", "ROWLOG", "CONN_LOG", "ADD16LOG", "DUMPMK", "PROBE_OUT", "SOURCE_DATE_EPOCH", "OWNCC_P", "NP"}   # places and numbers of processes: no influence on an answer
def version():
    h = hashlib.blake2b(digest_size=10); names = set()
    for f in sorted(glob.glob(HERE + "/*.py") + glob.glob(HERE + "/lay/*.py")): t = open(f, "rb").read(); h.update(f[len(HERE):].encode() + t); names |= set(re.findall(rb"environ(?:\.get\(|\[)\s*['\"](\w+)", t))
    for f in sorted(glob.glob(HERE + "/data/**", recursive=True)): s = os.stat(f); h.update(f"{f[len(HERE):]} {s.st_size} {s.st_mtime_ns if os.path.isfile(f) else 0}".encode())
    for n in sorted(names): n = n.decode(); n in PASS or n not in os.environ or h.update(f"{n}={os.environ[n]}".encode())
    return h.hexdigest()
VER = None
class Store:
    def __init__(s, name): s.name, s.d, s.at, s.fd = name, {}, 0, None
    def open(s):
        global VER
        if s.fd is None:
            s.fd = -1
            if DIR:
                try:
                    VER = VER or version(); os.makedirs(DIR, exist_ok=True); s.fd = os.open(f"{DIR}/{VER}.{s.name}", os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
                    for f in glob.glob(f"{DIR}/*.{s.name}"):   # versions not used for a week
                        if re.fullmatch(r"[0-9a-f]{20}", os.path.basename(f).split(".")[0]) and time.time() - os.stat(f).st_mtime > 7 * 86400 and VER not in f: os.unlink(f)
                except OSError: pass
        return s.fd >= 0
    def get(s, k):
        """text or None; k = hex"""
        if k in s.d: return s.d[k]
        if s.open() and os.fstat(s.fd).st_size > s.at:   # other processes have found something
            t = os.pread(s.fd, CAP * 2, s.at); e = t.rfind(b"\n") + 1; s.at += e
            for l in t[:e].decode("utf-8", "replace").split("\n"):
                q = l.split(" ", 2)
                if len(q) == 3 and q[1] == str(len(q[2])): s.d[q[0]] = q[2]
        return s.d.get(k)
    def put(s, k, t):
        if s.open() and "\n" not in t and k not in s.d and os.fstat(s.fd).st_size < CAP:
            s.d[k] = t
            try: os.write(s.fd, f"{k} {len(t)} {t}\n".encode())
            except OSError: s.fd = -1
