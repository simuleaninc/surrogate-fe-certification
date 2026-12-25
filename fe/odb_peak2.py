# abaqus python odb_peak2.py <odb> <out.json> [refined_first_label]
# As odb_peak.py, plus the location of the far-field peak and whether it lies in the locally refined (h/4) zone.
import sys, json, numpy as np
from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL
odbp, outp = sys.argv[1], sys.argv[2]
r0 = int(json.load(open(sys.argv[3]))['refined_first_label']) if len(sys.argv) > 3 else 10 ** 12
odb = openOdb(odbp, readOnly=True)
inst = list(odb.rootAssembly.instances.values())[0]
labs = np.array([n.label for n in inst.nodes]); xyz = np.array([n.coordinates for n in inst.nodes])
pos = dict(zip(labs, range(len(labs))))
cset = odb.rootAssembly.nodeSets["COUPLED"].nodes[0] if "COUPLED" in odb.rootAssembly.nodeSets.keys() else inst.nodeSets["COUPLED"].nodes
cx = np.array([n.coordinates for n in cset])
dmin = np.full(len(labs), 1e9)
for k in range(0, len(cx), 200):
    dmin = np.minimum(dmin, np.min(np.linalg.norm(xyz[:, None, :] - cx[None, k:k + 200, :], axis=2), axis=1))
far = dmin > 6.0
ref = labs >= r0
iface = set()
if "IFACE" in odb.rootAssembly.nodeSets.keys(): iface = set(n.label for n in odb.rootAssembly.nodeSets["IFACE"].nodes[0])
elif "IFACE" in inst.nodeSets.keys(): iface = set(n.label for n in inst.nodeSets["IFACE"].nodes)
ix = np.array([l in iface for l in labs], bool) if iface else np.zeros(len(labs), bool)
res = {}
for fr in odb.steps.values()[0].frames:
    if fr.loadCase is None: continue
    S = fr.fieldOutputs["S"].getSubset(position=ELEMENT_NODAL)
    acc = np.zeros((len(labs), 6)); cnt = np.zeros(len(labs))
    for blk in S.bulkDataBlocks:
        idx = np.array([pos[l] for l in blk.nodeLabels]); d = np.array(blk.data)
        np.add.at(acc, idx, d); np.add.at(cnt, idx, 1)
    s = acc / np.maximum(cnt, 1)[:, None]
    vm = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    i = int(np.argmax(np.where(far, vm, -1)))
    res[fr.loadCase.name] = {"vm_max_all": float(vm.max()), "vm_max_far": float(vm[i]), "n_nodes": int(len(labs)),
                             "peak_node": int(labs[i]), "peak_xyz": [float(v) for v in xyz[i]], "peak_in_refined": bool(ref[i]),
                             "peak_on_interface": bool(ix[i]),
                             "vm_max_far_refined": float(vm[far & ref].max()) if (far & ref).any() else 0.0,
                             "vm_max_far_coarse": float(vm[far & ~ref].max())}
json.dump(res, open(outp, "w"), indent=1)
odb.close()
