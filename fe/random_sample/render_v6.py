# Abaqus/CAE (File > Run Script). Renders FE figures for article_5 into figures\fe_renders. Logs to notes\render_log.txt.
# MODE file scripts\render_mode.txt: "geom" (6 designs + load model + L0 contours) or "l1" (h/2 contours).
from abaqus import *
from abaqusConstants import *
from viewerModules import *
import displayGroupOdbToolset as dgo
import os, traceback, json, time
import numpy as np
A5 = r"C:\work\surrogate-fe"
OUT = os.path.join(A5, "figures", "fe_renders_v6")
if not os.path.isdir(OUT): os.makedirs(OUT)
GCI = FIG = os.path.join(A5, "fe_runs", "deepjeb_v6")
LOG = open(os.path.join(A5, "notes", "render_v6b_log.txt"), "a")
def log(*a):
    LOG.write(time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a) + "\n"); LOG.flush()
VIEW = (1.0, -1.35, 0.85)          # elevated three-quarter view, z (vertical load direction) up

vp = session.viewports[session.currentViewportName]
vp.restore(); vp.setValues(width=300, height=225)
session.graphicsOptions.setValues(backgroundStyle=SOLID, backgroundColor='#FFFFFF', antiAlias=ON)
vp.viewportAnnotationOptions.setValues(triad=OFF, title=OFF, state=OFF, annotations=OFF, compass=OFF, legend=OFF)
session.printOptions.setValues(vpDecorations=OFF, vpBackground=ON, reduceColors=False)
session.pngOptions.setValues(imageSize=(2400, 1800))

def shoot(name):
    p = os.path.join(OUT, name)
    session.printToFile(fileName=p, format=PNG, canvasObjects=(vp,)); log("saved", p)

CAM_C = np.array([15.0, -72.0, 30.0]); CAM_W = 235.0

def cam(vec=VIEW, target=CAM_C, width=CAM_W, up=(0, 0, 1), tag=None):
    v = np.array(vec, float); v /= np.linalg.norm(v); t = np.array(target, float)
    vp.view.setProjection(projection=PARALLEL)
    vp.view.setValues(cameraPosition=tuple(t + 1000.0 * v), cameraTarget=tuple(t), cameraUpVector=up, width=width, height=width * 0.75)
    info = dict(vec=v.tolist(), target=t.tolist(), up=list(up), width=float(vp.view.width), height=float(vp.view.height),
                pos=list(vp.view.cameraPosition), tgt=list(vp.view.cameraTarget), upv=list(vp.view.cameraUpVector))
    if tag: json.dump(info, open(os.path.join(OUT, "camera_%s.json" % tag), "w"), indent=1)
    log("camera", tag, json.dumps(info))

def view(vec=VIEW):
    vp.view.setViewpoint(viewVector=vec, cameraUpVector=(0, 0, 1)); vp.view.fitView()

def gray():
    try:
        vp.enableMultipleColors(); vp.setColor(initialColor='#BDBDBD')
        cm = vp.colorMappings['Material']; vp.setColor(colorMapping=cm); vp.disableMultipleColors()
        cm2 = vp.colorMappings['Material']
        cm2.updateOverrides(overrides={'TI64': (True, '#BDBDBD', 'Default', '#BDBDBD')}); vp.setColor(colorMapping=cm2)
    except Exception as e:
        log("gray color failed", e)

def nodal_vm(odb, frame):
    inst = list(odb.rootAssembly.instances.values())[0]
    labs = np.array([n.label for n in inst.nodes]); xyz = np.array([n.coordinates for n in inst.nodes])
    pos = dict(zip(labs.tolist(), range(len(labs))))
    S = frame.fieldOutputs["S"].getSubset(position=ELEMENT_NODAL)
    acc = np.zeros((len(labs), 6)); cnt = np.zeros(len(labs))
    for blk in S.bulkDataBlocks:
        idx = np.array([pos[l] for l in blk.nodeLabels]); d = np.array(blk.data)
        np.add.at(acc, idx, d); np.add.at(cnt, idx, 1)
    s = acc / np.maximum(cnt, 1)[:, None]
    vm = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    return inst, labs, xyz, vm

def frame_of(odb, lc):
    st = list(odb.steps.values())[0]
    for i, fr in enumerate(st.frames):
        nm = fr.loadCase.name if fr.loadCase is not None else fr.description
        if lc in nm.upper(): return i, fr
    raise RuntimeError("no frame " + lc)

def contour_setup(vmax):
    vp.odbDisplay.display.setValues(plotState=(CONTOURS_ON_UNDEF,))
    vp.odbDisplay.setPrimaryVariable(variableLabel='S', outputPosition=ELEMENT_NODAL, refinement=(INVARIANT, 'Mises'))
    vp.odbDisplay.basicOptions.setValues(averagingThreshold=100, computeOrder=EXTRAPOLATE_AVERAGE_COMPUTE)
    vp.odbDisplay.contourOptions.setValues(maxAutoCompute=OFF, maxValue=vmax, minAutoCompute=OFF, minValue=0.0, numIntervals=10,
                                           showMaxLocation=OFF, outsideLimitsMode=SPECIFY, outsideLimitsAboveColor='#5A5A5A')
    vp.odbDisplay.commonOptions.setValues(visibleEdges=NONE)
    vp.viewportAnnotationOptions.setValues(legend=ON, legendBox=OFF, legendDecimalPlaces=0, legendNumberFormat=FIXED,
                                           legendFont='-*-arial-medium-r-normal-*-*-160-*-*-p-*-*-*', legendTitle=OFF)
    try:
        vp.viewportAnnotationOptions.setValues(legendMinMax=OFF)
    except Exception as e:
        log('legendMinMax', e)

def zoom_group(inst, labs, xyz, center, radius):
    near = set(labs[np.linalg.norm(xyz - center, axis=1) < radius].tolist())
    els = [e.label for e in inst.elements if any(c in near for c in e.connectivity)]
    leaf = dgo.LeafFromElementLabels(partInstanceName=inst.name, elementLabels=tuple(els))
    vp.odbDisplay.displayGroup.replace(leaf=leaf); return len(els)

def contour_pair(odbpath, tag, vmax=1600.0, radius=14.0):
    odb = session.openOdb(name=odbpath, readOnly=True); vp.setValues(displayedObject=odb)
    k, fr = frame_of(odb, "VER")
    inst, labs, xyz, vm = nodal_vm(odb, fr)
    cset = odb.rootAssembly.nodeSets["COUPLED"].nodes[0] if "COUPLED" in odb.rootAssembly.nodeSets.keys() else inst.nodeSets["COUPLED"].nodes
    cx = np.array([n.coordinates for n in cset]); far = np.ones(len(labs), bool)
    for j in range(0, len(cx), 200):
        far &= np.min(np.linalg.norm(xyz[:, None, :] - cx[None, j:j + 200, :], axis=2), axis=1) > 6.0
    ip = int(np.argmax(vm)); jf = int(np.argmax(np.where(far, vm, -1)))
    info = dict(odb=odbpath, frame=k, n_nodes=int(len(labs)), peak_all=float(vm[ip]), peak_node=int(labs[ip]), peak_xyz=xyz[ip].tolist(),
                peak_far=float(vm[jf]), far_node=int(labs[jf]), far_xyz=xyz[jf].tolist())
    log(tag, json.dumps(info)); json.dump(info, open(os.path.join(OUT, "contour_%s_info.json" % tag), "w"), indent=1)
    vp.odbDisplay.setFrame(step=0, frame=k)
    vp.odbDisplay.displayGroup.replace(leaf=dgo.LeafFromPartInstance(partInstanceName=(inst.name,)))
    contour_setup(600.0); cam(tag="full"); shoot("contour_%s_full_VER.png" % tag)
    contour_setup(1600.0); cam(vec=(0.35, -0.55, -0.80), target=xyz[ip], width=34.0, tag="zoom_%s" % tag); shoot("contour_%s_zoom_peak_VER.png" % tag)
    cam(vec=VIEW, target=xyz[jf], width=40.0, tag="zoomfar_%s" % tag); contour_setup(600.0); shoot("contour_%s_zoom_far_VER.png" % tag)

BIG = '-*-arial-medium-r-normal-*-*-320-*-*-p-*-*-*'
L2D = GCI
CREASE = np.array(json.load(open(os.path.join(GCI, "peak_10_30_L2.json")))["DIA"]["peak_xyz"]); NRM = (0.628, 0.37, 0.684)
LG = vp.lightOptions
def light(kind):
    """soft: diffuse light without highlights. flat: contour colors exactly as in the legend."""
    try:
        for q in range(8): LG.lights[q].setValues(specularColor='#000000')
    except Exception as e: log("specular", e)
    try:
        if kind == "flat": LG.setValues(ambientColor='#FFFFFF'); LG.lights[0].setValues(diffuseColor='#000000')
        elif kind == "semi": LG.setValues(ambientColor='#B0B0B0'); LG.lights[0].setValues(diffuseColor='#606060')
        else: LG.setValues(ambientColor='#505050'); LG.lights[0].setValues(diffuseColor='#B4B4B4')
    except Exception as e: log("light", kind, e)
def legend(on, big=False):
    vp.viewportAnnotationOptions.setValues(legend=ON if on else OFF)
    if big: vp.viewportAnnotationOptions.setValues(legendFont=BIG)
PEAK = np.array(json.load(open(os.path.join(A5, "figures", "fe_renders", "contour_L0_info.json")))["peak_xyz"])
def full(odb): 
    inst = list(odb.rootAssembly.instances.values())[0]
    vp.odbDisplay.displayGroup.replace(leaf=dgo.LeafFromPartInstance(partInstanceName=(inst.name,))); return inst
def step(name, f):
    try: f()
    except Exception: log("FAIL", name, traceback.format_exc())
def contours():
    for p, t in [(os.path.join(GCI, "dj_10_30_L0.odb"), "L0"), (os.path.join(FIG, "dj_10_30_L1.odb"), "L1")]:
        odb = session.openOdb(name=p, readOnly=True); vp.setValues(displayedObject=odb)
        k, fr = frame_of(odb, "VER"); vp.odbDisplay.setFrame(step=0, frame=k); full(odb)
        for kind in ["flat", "semi"]:
            contour_setup(600.0); light(kind); legend(False); vp.odbDisplay.commonOptions.setValues(visibleEdges=FEATURE)
            if t == "L0": cam(tag="full"); shoot("full600_%s_%s.png" % (t, kind))
            contour_setup(1600.0); legend(False); vp.odbDisplay.commonOptions.setValues(visibleEdges=FEATURE)
            cam(vec=(0.35, -0.55, -0.80), target=PEAK, width=34.0, tag="zoom_%s" % t); shoot("zoom1600_%s_%s.png" % (t, kind))
            if t == "L0": cam(vec=(0.35, -0.55, -0.80), target=CAM_C, width=CAM_W, tag="below"); shoot("below1600_%s_%s.png" % (t, kind))
        contour_setup(600.0); legend(True, True); cam(target=CAM_C + np.array([0.0, 5000.0, 0.0]), width=CAM_W); shoot("legend600_%s.png" % t)
        contour_setup(1600.0); legend(True, True); cam(target=CAM_C + np.array([0.0, 5000.0, 0.0]), width=CAM_W); shoot("legend1600_%s.png" % t)
def creases():
    for p, t in [(os.path.join(GCI, "dj_10_30_L0.odb"), "L0"), (os.path.join(FIG, "dj_10_30_L1.odb"), "L1"), (os.path.join(L2D, "dj_10_30_L2.odb"), "L2")]:
        odb = session.openOdb(name=p, readOnly=True); vp.setValues(displayedObject=odb)
        k, fr = frame_of(odb, "DIA"); vp.odbDisplay.setFrame(step=0, frame=k); inst = full(odb); contour_setup(450.0)
        labs = np.array([n.label for n in inst.nodes]); xyz = np.array([n.coordinates for n in inst.nodes])
        zoom_group(inst, labs, xyz, CREASE, 9.0)
        for kind in ["flat", "semi"]:
            contour_setup(450.0); light(kind); legend(False); vp.odbDisplay.commonOptions.setValues(visibleEdges=ALL)
            cam(vec=NRM, target=CREASE, width=14.0, tag="creaseD_%s" % t); shoot("creaseD_%s_%s.png" % (t, kind))
        contour_setup(450.0); legend(True, True); cam(vec=NRM, target=CREASE + np.array([0.0, 5000.0, 0.0]), width=14.0); shoot("legend450_%s.png" % t)
def rawpeak():
    for t in ("L0", "L1"):
        odb = session.openOdb(name=os.path.join(GCI, "dj_10_30_%s.odb" % t), readOnly=True); k, fr = frame_of(odb, "VER")
        inst, labs, xyz, vm = nodal_vm(odb, fr); i = int(np.argmax(vm))
        json.dump(dict(peak_all=float(vm[i]), peak_node=int(labs[i]), peak_xyz=xyz[i].tolist()), open(os.path.join(OUT, "contour_%s_info.json" % t), "w"))
def noedges():
    for p, t in [(os.path.join(GCI, "dj_10_30_L0.odb"), "L0"), (os.path.join(FIG, "dj_10_30_L1.odb"), "L1")]:
        odb = session.openOdb(name=p, readOnly=True); vp.setValues(displayedObject=odb)
        k, fr = frame_of(odb, "VER"); vp.odbDisplay.setFrame(step=0, frame=k); full(odb)
        contour_setup(1600.0); light("semi"); legend(False); vp.odbDisplay.commonOptions.setValues(visibleEdges=NONE)
        cam(vec=(0.35, -0.55, -0.80), target=PEAK, width=34.0, tag="zoom_%s" % t); shoot("zoom1600_%s_noedge.png" % t)
        if t == "L0": cam(vec=(0.35, -0.55, -0.80), target=CAM_C, width=CAM_W, tag="below"); shoot("below1600_%s_noedge.png" % t)
try:
    log("=== start v6b")
    step("creases", creases); step("rawpeak", rawpeak)
    log("=== end v6b")
except Exception:
    log("FATAL", traceback.format_exc())
LOG.close()
