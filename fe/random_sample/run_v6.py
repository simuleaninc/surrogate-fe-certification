# v6 refinement study: dataset mesh (L0), h/2 (L1) and h/2 with local h/4 (L2), couplings extended to every node of the held faces
import json, os, subprocess, sys, time
A5 = r"C:\work\surrogate-fe"
S = os.path.join(A5, "scripts", "v6"); W = os.path.join(A5, "fe_runs", "deepjeb_v6"); D = os.path.join(A5, "data", "deepjeb", "decks", "SolverDeck")
PY = sys.executable; ABQ = r"C:\SIMULIA\Commands\abaqus.bat"
env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
os.makedirs(W, exist_ok=True); os.chdir(W)
def run(*c):
    t = time.time(); r = subprocess.call(list(c), env=env); print("   [%s] rc %s, %.0f s" % (" ".join(os.path.basename(x) for x in c[:4]), r, time.time() - t), flush=True); return r
def abq(*c): return run("cmd", "/c", ABQ, *c)
def solve(job): return abq("job=" + job, "input=" + job + ".inp", "cpus=12", "interactive", "ask_delete=OFF")
def one(n, frac="0.70", tag=""):
    done = "at_%s%s_L1.json" % (n, tag)
    if os.path.exists(done): return
    print("=== %s%s %s" % (n, tag, time.strftime("%d %b %H:%M:%S")), flush=True)
    deck = os.path.join(D, n + ".fem"); a, b, c = ("dj_%s_L%d" % (n, k) for k in range(3))
    if not os.path.exists("peak_%s_L1.json" % n):
        run(PY, "-u", os.path.join(S, "fem2inp_v6.py"), deck, W)
        solve(a); abq("python", os.path.join(S, "odb_peak2.py"), a + ".odb", "peak_%s_L0.json" % n)
        solve(b); abq("python", os.path.join(S, "odb_peak2.py"), b + ".odb", "peak_%s_L1.json" % n)
    h = "hot_%s%s.json" % (n, tag)
    abq("python", os.path.join(S, "hot_nodes.py"), a + ".odb", h, frac)
    o = W if not tag else os.path.join(W, "z" + tag); os.makedirs(o, exist_ok=True); os.chdir(o)
    run(PY, "-u", os.path.join(S, "fem2inp_l2_v6.py"), deck, o, os.path.join(W, h))
    solve(c); p2 = os.path.join(W, "peak_%s%s_L2.json" % (n, tag))
    abq("python", os.path.join(S, "odb_peak2.py"), c + ".odb", p2, "l2_%s.json" % n); os.chdir(W)
    if not os.path.exists(p2): print("!!! FAILED", n, flush=True); return
    abq("python", os.path.join(S, "at_peak.py"), a + ".odb", p2, "at_%s%s_L0.json" % (n, tag))
    abq("python", os.path.join(S, "at_peak.py"), b + ".odb", p2, done)
    if n != "10_30":
        for f in (b + ".odb", b + ".inp", c + ".inp"):
            if os.path.exists(f): os.remove(f)
one("10_30"); one("10_30", "0.85", "_z85")
for n in json.load(open(os.path.join(S, "sample20.json")))["designs"]:
    t = time.time()
    while not os.path.exists(os.path.join(D, n + ".fem")):
        if time.time() - t > 5400: print("!!! NO DECK", n, flush=True); break
        time.sleep(20)
    else: one(n)
print("ALLDONE", time.strftime("%d %b %H:%M:%S"), flush=True)
