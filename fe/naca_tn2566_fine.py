# Abaqus/CAE 2024 (File > Run Script). Reproduces NACA TN-2566 (Hardrath & Ohman 1951) elastic stress
# concentration factors for notched (N2,N4,N6) and filleted (F2,F4,F6) 24S-T3 panels, 48 x 142 in, t = 1/8 in.
# Plane stress, CPS6 quadratic triangles, symmetry models, 3 mesh levels (arc element size ratio 2) for GCI.
import os
A5_ROOT = os.environ.get("A5_ROOT", os.getcwd())  # repository root; run scripts from there or set A5_ROOT
from abaqus import *
from abaqusConstants import *
import mesh, json, math, os
from odbAccess import openOdb
OUT = os.path.join(A5_ROOT, "fe_runs", "naca_tn2566")
if not os.path.isdir(OUT): os.makedirs(OUT)
os.chdir(OUT)
SPECS = [("N2", "N", 6.750, 2.08), ("N4", "N", 1.187, 4.26), ("N6", "N", 0.484, 6.41),
         ("F2", "F", 3.703, 1.88), ("F4", "F", 0.656, 3.87), ("F6", "F", 0.266, 5.44)]
E, NU, T, SIG = 10.6e6, 0.33, 0.125, 1000.0   # psi, in; SIG = gross traction (psi)
NARC = [32, 64, 128]                           # finer arc discretization (refinement ratio 2)
GLOBAL = 1.0                                    # in

def orient_bias(p, edge, finept, hmin, hmax):
    v = edge.getVertices()
    c0 = p.vertices[v[0]].pointOn[0]
    d0 = math.hypot(c0[0] - finept[0], c0[1] - finept[1])
    c1 = p.vertices[v[1]].pointOn[0]
    d1 = math.hypot(c1[0] - finept[0], c1[1] - finept[1])
    es = p.edges[edge.index:edge.index + 1]
    if d0 < d1:
        p.seedEdgeByBias(biasMethod=SINGLE, end1Edges=es, minSize=hmin, maxSize=hmax, constraint=FINER)
    else:
        p.seedEdgeByBias(biasMethod=SINGLE, end2Edges=es, minSize=hmin, maxSize=hmax, constraint=FINER)

def build(name, kind, R, narc):
    mname = "%s_fine_n%d" % (name, narc)
    m = mdb.Model(name=mname)
    s = m.ConstrainedSketch(name="s", sheetSize=400.0)
    c45 = math.cos(math.pi / 4)
    if kind == "N":   # quarter model: x in [0,24], y in [0,71]; net section on y=0; notch root at (16,0)
        s.Line(point1=(0.0, 0.0), point2=(16.0, 0.0))
        s.ArcByCenterEnds(center=(16.0 + R, 0.0), point1=(16.0, 0.0), point2=(16.0 + R, R), direction=CLOCKWISE)
        s.Line(point1=(16.0 + R, R), point2=(24.0, R))
        s.Line(point1=(24.0, R), point2=(24.0, 71.0))
        s.Line(point1=(24.0, 71.0), point2=(0.0, 71.0))
        s.Line(point1=(0.0, 71.0), point2=(0.0, 0.0))
        arcmid = (16.0 + R - R * c45, R * c45, 0.0)
        top_y, top_mid = 71.0, (12.0, 71.0, 0.0)
        e_a = ((8.0, 0.0, 0.0), (16.0, 0.0))                 # (pick point, fine end)
        e_b = (((16.0 + R + 24.0) / 2, R, 0.0), (16.0 + R, R))
        root = (16.0, 0.0)
    else:             # half model: x in [0,24]; narrow (32 in) y in [0,71], wide (48 in) y in [71,142]
        s.Line(point1=(0.0, 0.0), point2=(16.0, 0.0))
        s.Line(point1=(16.0, 0.0), point2=(16.0, 71.0 - R))
        s.ArcByCenterEnds(center=(16.0 + R, 71.0 - R), point1=(16.0, 71.0 - R), point2=(16.0 + R, 71.0), direction=CLOCKWISE)
        s.Line(point1=(16.0 + R, 71.0), point2=(24.0, 71.0))
        s.Line(point1=(24.0, 71.0), point2=(24.0, 142.0))
        s.Line(point1=(24.0, 142.0), point2=(0.0, 142.0))
        s.Line(point1=(0.0, 142.0), point2=(0.0, 0.0))
        arcmid = (16.0 + R - R * c45, 71.0 - R + R * c45, 0.0)
        top_y, top_mid = 142.0, (12.0, 142.0, 0.0)
        e_a = ((16.0, (71.0 - R) / 2, 0.0), (16.0, 71.0 - R))
        e_b = (((16.0 + R + 24.0) / 2, 71.0, 0.0), (16.0 + R, 71.0))
        root = None
    p = m.Part(name="P", dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)
    p.BaseShell(sketch=s)
    mat = m.Material(name="AL24ST3"); mat.Elastic(table=((E, NU),))
    m.HomogeneousSolidSection(name="SEC", material="AL24ST3", thickness=T)
    p.SectionAssignment(region=p.Set(faces=p.faces, name="ALL"), sectionName="SEC")
    arc = p.edges.findAt((arcmid,))
    p.Set(edges=arc, name="ARC")
    harc = (math.pi * R / 2.0) / narc
    gl = max(GLOBAL, 2.0 * harc)
    p.seedPart(size=gl, deviationFactor=0.1, minSizeFactor=0.1)
    p.seedEdgeBySize(edges=arc, size=harc, constraint=FINER)
    for pick, fine in (e_a, e_b):
        ed = p.edges.findAt((pick,))[0]
        orient_bias(p, ed, fine, harc, gl)
    p.setMeshControls(regions=p.faces, elemShape=TRI, technique=FREE)
    p.setElementType(regions=(p.faces,), elemTypes=(mesh.ElemType(elemCode=CPS6, elemLibrary=STANDARD),))
    p.generateMesh()
    a = m.rootAssembly; inst = a.Instance(name="I", part=p, dependent=ON)
    m.StaticStep(name="Load", previous="Initial")
    xs = inst.edges.findAt(((0.0, 1.0, 0.0),))
    m.XsymmBC(name="XS", createStepName="Initial", region=a.Set(edges=xs, name="XS"))
    ys = inst.edges.findAt(((8.0, 0.0, 0.0),))
    m.YsymmBC(name="YS", createStepName="Initial", region=a.Set(edges=ys, name="YS"))
    top = inst.edges.findAt((top_mid,))
    m.Pressure(name="T", createStepName="Load", region=a.Surface(side1Edges=top, name="TOP"), magnitude=-SIG)
    m.fieldOutputRequests["F-Output-1"].setValues(variables=("S", "U"))
    j = mdb.Job(name=mname, model=mname, numCpus=4, numDomains=4)
    j.submit(); j.waitForCompletion()
    odb = openOdb(mname + ".odb", readOnly=True)
    fr = odb.steps["Load"].frames[-1]
    ns = odb.rootAssembly.instances["I"].nodeSets["ARC"]
    vals = fr.fieldOutputs["S"].getSubset(region=ns, position=ELEMENT_NODAL).values
    acc = {}
    for v in vals:
        a3 = acc.setdefault(v.nodeLabel, [0.0, 0.0, 0.0, 0])
        a3[0] += v.data[0]; a3[1] += v.data[1]; a3[2] += v.data[3]; a3[3] += 1
    smax = -1e30
    for lab, (s11, s22, s12, n) in acc.items():
        s11, s22, s12 = s11 / n, s22 / n, s12 / n
        sp = 0.5 * (s11 + s22) + math.sqrt((0.5 * (s11 - s22)) ** 2 + s12 ** 2)
        smax = max(smax, sp)
    nel = len(odb.rootAssembly.instances["I"].elements)
    odb.close()
    return smax / (SIG * 48.0 / 32.0), nel, harc

res = {}
for name, kind, R, kexp in SPECS:
    rows = []
    for n in NARC:
        k, nel, h = build(name, kind, R, n)
        rows.append({"narc": n, "h_arc_in": h, "K_FE": k, "n_elem": nel})
    f3, f2, f1 = rows[0]["K_FE"], rows[1]["K_FE"], rows[2]["K_FE"]
    r = 2.0
    try:
        p_obs = math.log(abs((f3 - f2) / (f2 - f1))) / math.log(r)
    except Exception:
        p_obs = float("nan")
    p_use = p_obs if (p_obs == p_obs and 0.5 < p_obs < 4.0) else 2.0
    gci = 1.25 * abs((f1 - f2) / f1) / (r ** p_use - 1.0)
    res[name] = {"R_in": R, "K_exp": kexp, "levels": rows, "p_observed": p_obs, "p_used": p_use,
                 "GCI_fine": gci, "K_FE_fine": f1, "rel_dev_vs_exp": (f1 - kexp) / kexp}
    json.dump(res, open(os.path.join(OUT, "naca_tn2566_fine.json"), "w"), indent=1)
mdb.saveAs(pathName=os.path.join(OUT, "naca_tn2566_fine.cae"))
