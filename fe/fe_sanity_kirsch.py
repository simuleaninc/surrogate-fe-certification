# Sanity check of the K-extraction pipeline: circular hole (r = 0.5 in) in a 48 x 142 in plate under remote tension.
# Reference: Howland finite-width correction is negligible at d/W = 1/48; Kt(gross) -> 3.0 (Kirsch).
import os
A5_ROOT = os.environ.get("A5_ROOT", os.getcwd())  # repository root; run scripts from there or set A5_ROOT
from abaqus import *
from abaqusConstants import *
import mesh, json, math, os
from odbAccess import openOdb
OUT = os.path.join(A5_ROOT, "fe_runs", "naca_tn2566")
os.chdir(OUT)
res = {}
for n in [8, 16, 32]:
    name = "KIRSCH_n%d" % n
    m = mdb.Model(name=name); s = m.ConstrainedSketch(name="s", sheetSize=400.0)
    r = 0.5
    s.Line(point1=(r, 0.0), point2=(24.0, 0.0)); s.Line(point1=(24.0, 0.0), point2=(24.0, 71.0))
    s.Line(point1=(24.0, 71.0), point2=(0.0, 71.0)); s.Line(point1=(0.0, 71.0), point2=(0.0, r))
    s.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, r), point2=(r, 0.0), direction=CLOCKWISE)
    p = m.Part(name="P", dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY); p.BaseShell(sketch=s)
    m.Material(name="M").Elastic(table=((10.6e6, 0.33),))
    m.HomogeneousSolidSection(name="S", material="M", thickness=0.125)
    p.SectionAssignment(region=p.Set(faces=p.faces, name="ALL"), sectionName="S")
    c = math.cos(math.pi / 4); arc = p.edges.findAt(((r * c, r * c, 0.0),)); p.Set(edges=arc, name="ARC")
    h = (math.pi * r / 2) / n
    p.seedPart(size=1.0); p.seedEdgeBySize(edges=arc, size=h, constraint=FINER)
    for pick, fine in (((12.0, 0.0, 0.0), (r, 0.0)), ((0.0, 35.0, 0.0), (0.0, r))):
        e = p.edges.findAt((pick,))[0]; v = e.getVertices(); c0 = p.vertices[v[0]].pointOn[0]
        es = p.edges[e.index:e.index + 1]
        if math.hypot(c0[0] - fine[0], c0[1] - fine[1]) < 1e-3:
            p.seedEdgeByBias(biasMethod=SINGLE, end1Edges=es, minSize=h, maxSize=1.0, constraint=FINER)
        else:
            p.seedEdgeByBias(biasMethod=SINGLE, end2Edges=es, minSize=h, maxSize=1.0, constraint=FINER)
    p.setMeshControls(regions=p.faces, elemShape=TRI, technique=FREE)
    p.setElementType(regions=(p.faces,), elemTypes=(mesh.ElemType(elemCode=CPS6, elemLibrary=STANDARD),))
    p.generateMesh()
    a = m.rootAssembly; i = a.Instance(name="I", part=p, dependent=ON)
    m.StaticStep(name="Load", previous="Initial")
    m.XsymmBC(name="XS", createStepName="Initial", region=a.Set(edges=i.edges.findAt(((0.0, 35.0, 0.0),)), name="XS"))
    m.YsymmBC(name="YS", createStepName="Initial", region=a.Set(edges=i.edges.findAt(((12.0, 0.0, 0.0),)), name="YS"))
    m.Pressure(name="T", createStepName="Load", region=a.Surface(side1Edges=i.edges.findAt(((12.0, 71.0, 0.0),)), name="TOP"), magnitude=-1000.0)
    j = mdb.Job(name=name, model=name, numCpus=4, numDomains=4); j.submit(); j.waitForCompletion()
    odb = openOdb(name + ".odb", readOnly=True); fr = odb.steps["Load"].frames[-1]
    ns = odb.rootAssembly.instances["I"].nodeSets["ARC"]
    acc = {}
    for v in fr.fieldOutputs["S"].getSubset(region=ns, position=ELEMENT_NODAL).values:
        t = acc.setdefault(v.nodeLabel, [0, 0, 0, 0]); t[0] += v.data[0]; t[1] += v.data[1]; t[2] += v.data[3]; t[3] += 1
    smax = max(0.5 * (a1 + b1) / k + math.sqrt((0.5 * (a1 - b1) / k) ** 2 + (c1 / k) ** 2) for a1, b1, c1, k in acc.values())
    odb.close()
    res[name] = smax / 1000.0
    json.dump(res, open(os.path.join(OUT, "kirsch_sanity.json"), "w"), indent=1)
