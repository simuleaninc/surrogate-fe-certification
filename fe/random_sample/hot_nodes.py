# abaqus python hot_nodes.py <L0 odb> <out.json> [frac]
# Far-field (>6 mm from coupled nodes) nodes whose nodal-averaged von Mises stress is at least frac of the
# far-field peak of any load case. Used to place the local h/4 refinement of the third mesh level.
import sys, json, numpy as np
from odbAccess import openOdb
from abaqusConstants import ELEMENT_NODAL
odbp, outp = sys.argv[1], sys.argv[2]
frac = float(sys.argv[3])  # fraction of the far-field peak of each load case; 0.70 for the v5 runs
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
hot = set(); info = {}
for fr in odb.steps.values()[0].frames:
    if fr.loadCase is None: continue
    S = fr.fieldOutputs["S"].getSubset(position=ELEMENT_NODAL)
    acc = np.zeros((len(labs), 6)); cnt = np.zeros(len(labs))
    for blk in S.bulkDataBlocks:
        idx = np.array([pos[l] for l in blk.nodeLabels]); d = np.array(blk.data)
        np.add.at(acc, idx, d); np.add.at(cnt, idx, 1)
    s = acc / np.maximum(cnt, 1)[:, None]
    vm = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    m = vm[far].max(); sel = far & (vm >= frac * m)
    hot.update(int(v) for v in labs[sel])
    i = int(np.argmax(np.where(far, vm, -1)))
    info[fr.loadCase.name] = dict(far_max=float(m), n_hot=int(sel.sum()), peak_node=int(labs[i]), peak_xyz=[float(v) for v in xyz[i]], peak_dist=float(dmin[i]))
json.dump(dict(frac=frac, hot=sorted(hot), info=info), open(outp, "w"), indent=1)
odb.close()
