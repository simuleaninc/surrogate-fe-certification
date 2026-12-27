# stream SolverDeck.tar.gz of DeepJEB and keep only the OptiStruct decks of the sampled designs
import json, os, sys, tarfile, time, urllib.request
A5 = r"C:\work\surrogate-fe"
OUT = os.path.join(A5, "data", "deepjeb", "decks", "SolverDeck")
URL = "https://huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB/resolve/main/SolverDeck.tar.gz"
want = set(json.load(open(os.path.join(A5, "scripts", "v6", "sample20.json")))["designs"])
want = {w for w in want if not os.path.exists(os.path.join(OUT, w + ".fem"))}
class Resume:
    def __init__(s): s.pos = 0; s.r = None; s.t = time.time(); s.last = 0
    def read(s, n=-1):
        for k in range(200):
            try:
                if s.r is None:
                    s.r = urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": "bytes=%d-" % s.pos, "User-Agent": "Mozilla/5.0"}), timeout=60)
                b = s.r.read(n)
                if not b and s.r.length: raise IOError("short read")
                s.pos += len(b)
                if s.pos - s.last > 1 << 30: s.last = s.pos; print("%.1f GB %.0f MB/s left %d" % (s.pos / 1e9, s.pos / 1e6 / (time.time() - s.t), len(want)), flush=True)
                return b
            except Exception as e:
                print("retry", s.pos, e, flush=True); s.r = None; time.sleep(5)
        raise IOError("gave up")
print("missing decks", len(want), sorted(want), flush=True)
if want:
    with tarfile.open(fileobj=Resume(), mode="r|gz", bufsize=1 << 20) as t:
        for m in t:
            n = os.path.splitext(os.path.basename(m.name))[0]
            if n in want and m.name.endswith(".fem"):
                d = t.extractfile(m).read(); p = os.path.join(OUT, n + ".fem")
                open(p + ".part", "wb").write(d); os.replace(p + ".part", p); want.discard(n); print("got", n, len(want), "left", flush=True)
                if not want: break
print("DECKS DONE, missing", sorted(want), flush=True)
