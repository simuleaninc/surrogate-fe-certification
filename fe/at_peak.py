# abaqus python at_peak.py <odb> <peak_L2.json> <out.json>
# Nodal von Mises stress (averaged as in odb_peak2.py) around the h/4 far-field peak of every load case, and the far-field peak of this mesh.
import sys, json, numpy as np
from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL
odbp, pkp, outp = sys.argv[1:4]
pk = json.load(open(pkp)); odb = openOdb(odbp, readOnly=True)
inst = list(odb.rootAssembly.instances.values())[0]
labs = np.array([n.label for n in inst.nodes]); xyz = np.array([n.coordinates for n in inst.nodes])
pos = np.zeros(labs.max() + 1, int); pos[labs] = np.arange(len(labs))
cset = odb.rootAssembly.nodeSets["COUPLED"].nodes[0] if "COUPLED" in odb.rootAssembly.nodeSets.keys() else inst.nodeSets["COUPLED"].nodes
cx = np.array([n.coordinates for n in cset]); dmin = np.full(len(labs), 1e9)
for k in range(0, len(cx), 200):
    dmin = np.minimum(dmin, np.min(np.linalg.norm(xyz[:, None, :] - cx[None, k:k + 200, :], axis=2), axis=1))
far = dmin > 6.0; res = {}
for fr in odb.steps.values()[0].frames:
    if fr.loadCase is None: continue
    S = fr.fieldOutputs["S"].getSubset(position=ELEMENT_NODAL)
    acc = np.zeros((len(labs), 6)); cnt = np.zeros(len(labs))
    for blk in S.bulkDataBlocks:
        idx = pos[np.array(blk.nodeLabels)]; d = np.array(blk.data)
        np.add.at(acc, idx, d); np.add.at(cnt, idx, 1)
    s = acc / np.maximum(cnt, 1)[:, None]
    vm = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    i = int(np.argmax(np.where(far, vm, -1))); out = {"vm_max_far": float(vm[i]), "peak_node": int(labs[i]), "peak_xyz": [float(v) for v in xyz[i]]}
    for l in ["VER", "HOR", "DIA", "TOR"]:      # stress of this load case at the h/4 peak location of the same load case
        if l not in fr.loadCase.name.upper(): continue
        d = np.linalg.norm(xyz - np.array(pk[l]["peak_xyz"]), axis=1); j = np.where((d < 3.0) & (cnt > 0))[0]; j = j[np.argsort(d[j])]
        out["near"] = [[float(d[q]), float(vm[q])] + [float(v) for v in xyz[q]] + [bool(far[q])] for q in j[:1500]]
        out["shift"] = float(np.linalg.norm(xyz[i] - np.array(pk[l]["peak_xyz"])))
    res[fr.loadCase.name] = out
json.dump(res, open(outp, "w")); odb.close(); print("ok " + outp)
