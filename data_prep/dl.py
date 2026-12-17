import os
A5_ROOT = os.environ.get("A5_ROOT", os.getcwd())  # repository root; run scripts from there or set A5_ROOT
import os, sys, time, urllib.request
BASE = os.path.join(A5_ROOT, "data")
HF = "https://huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB/resolve/main/"
files = [("deepjeb", "Scalar.tar.gz"), ("deepjeb", "Metadata.tar.gz"), ("deepjeb", "LICENSE.txt"), ("deepjeb", "README.md"), ("deepjeb", "SurfaceMesh.tar.gz")]
def get(url, dst, limit=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    have = os.path.getsize(dst) if os.path.exists(dst) else 0
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have, "User-Agent": "Mozilla/5.0"})
    t0 = time.time(); n = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "ab") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b); n += len(b)
            if n % (1 << 28) < (1 << 22):
                print("%s %.0f MB %.1f MB/s" % (os.path.basename(dst), (have + n) / 1e6, n / 1e6 / (time.time() - t0 + 1e-9)), flush=True)
            if limit and have + n >= limit: break
    print("DONE", dst, have + n, flush=True)
if __name__ == "__main__":
  for sub, name in files:
      for attempt in range(5):
          try:
              get(HF + name, os.path.join(BASE, sub, name)); break
          except Exception as e:
              print("RETRY", name, e, flush=True); time.sleep(10)
  # first 1.5 GB of SolverDeck to inspect solver, loads, material
  try:
      get(HF + "SolverDeck.tar.gz", os.path.join(BASE, "deepjeb", "SolverDeck_head.tar.gz"), limit=1_500_000_000)
  except Exception as e:
      print("SolverDeck head", e, flush=True)
  print("ALLDONE", flush=True)
