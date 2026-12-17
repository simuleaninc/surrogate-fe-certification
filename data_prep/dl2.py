import os
A5_ROOT = os.environ.get("A5_ROOT", os.getcwd())  # repository root; run scripts from there or set A5_ROOT
import os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from dl import get
BASE = os.path.join(A5_ROOT, "data", "simjeb")
DV = "https://dataverse.harvard.edu/api/access/datafile/%d"
files = [(4639239, "all_bracket_metadata.tab"), (4639240, "README.txt"), (4640735, "SimJEB_sample_files.zip"),
         (4640042, "SimJEB_surfmesh_obj.zip"), (4639266, "SimJEB_cad_stp.zip"), (4640545, "SimJEB_fea_fem_firsthalf.zip")]
for fid, name in files:
    for attempt in range(5):
        try:
            get(DV % fid, os.path.join(BASE, name)); break
        except Exception as e:
            print("RETRY", name, e, flush=True); time.sleep(10)
print("ALLDONE2", flush=True)
