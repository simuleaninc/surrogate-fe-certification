# abaqus python odb_peak.py <odb> <out.json> : peak nodal-averaged von Mises per load case, all nodes and
# excluding nodes within 6 mm of coupled (RBE) nodes.
import sys, json, numpy as np
from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL
odbp, outp = sys.argv[1], sys.argv[2]
odb = openOdb(odbp, readOnly=True)
inst = list(odb.rootAssembly.instances.values())[0]
labs = np.array([n.label for n in inst.nodes]); xyz = np.array([n.coordinates for n in inst.nodes])
pos = dict(zip(labs, range(len(labs))))
cset = odb.rootAssembly.nodeSets["COUPLED"].nodes[0] if "COUPLED" in odb.rootAssembly.nodeSets.keys() else inst.nodeSets["COUPLED"].nodes
cx = np.array([n.coordinates for n in cset])
far = np.ones(len(labs), bool)
for k in range(0, len(cx), 200):
    d = np.min(np.linalg.norm(xyz[:, None, :] - cx[None, k:k + 200, :], axis=2), axis=1)
    far &= d > 6.0
res = {}
for fr in odb.steps.values()[0].frames:
    name = fr.description.split()[-1] if fr.loadCase is None else fr.loadCase.name
    S = fr.fieldOutputs["S"].getSubset(position=ELEMENT_NODAL)
    acc = np.zeros((len(labs), 6)); cnt = np.zeros(len(labs))
    for blk in S.bulkDataBlocks:
        idx = np.array([pos[l] for l in blk.nodeLabels]); d = np.array(blk.data)
        np.add.at(acc, idx, d); np.add.at(cnt, idx, 1)
    s = acc / np.maximum(cnt, 1)[:, None]
    vm = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    res[name] = {"vm_max_all": float(vm.max()), "vm_max_far": float(vm[far].max()), "n_nodes": int(len(labs))}
json.dump(res, open(outp, "w"), indent=1)
odb.close()
