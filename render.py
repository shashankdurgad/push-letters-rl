"""Path-traced video of a recorded Isaac run. Poses are replayed; no physics runs here.

    ./iso.sh render.py --run runs/spell.npz --env 0 --out renders/v1 [--stills]
"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--env", type=int, default=0); p.add_argument("--out", default="renders/v1")
p.add_argument("--width", type=int, default=1920); p.add_argument("--height", type=int, default=1080); p.add_argument("--fps", type=int, default=30); p.add_argument("--spp", type=int, default=48)
p.add_argument("--stills", action="store_true"); p.add_argument("--timing", action="store_true"); p.add_argument("--limit", type=int, default=0, help="stop after this many frames"); p.add_argument("--shots", default=os.path.join(HERE, "shots.json")); a = p.parse_args()
a.run, a.out = os.path.join(HERE, a.run), os.path.join(HERE, a.out); os.makedirs(a.out + "/frames", exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": a.width, "height": a.height})
import carb, omni.replicator.core as rep, omni.usd, shapely
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from shapely.geometry import Polygon
from shapely.ops import unary_union
from isaacsim.storage.native import get_assets_root_path
import glyphs as G
ROD = 0.24
d = np.load(a.run); rec = d["rec"][:, a.env]; chars = str(d["chars"]); links = [str(x) for x in d["links"]]; org = d["origin"][a.env]; FPS_REC = int(d["fps"]); n = len(chars)
rec = rec.copy(); rec[..., :3] -= org; T = len(rec)
omni.usd.get_context().new_stage(); stage = omni.usd.get_context().get_stage(); UsdGeom.SetStageUpAxis(stage, "Z"); UsdGeom.SetStageMetersPerUnit(stage, 1)
carb.settings.get_settings().set_bool("/app/player/playSimulations", False)


def material(name, color, rough=.5, metal=0., coat=0., emit=None):
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}"); s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S"); s.CreateIdAttr("UsdPreviewSurface"); F = Sdf.ValueTypeNames
    s.CreateInput("diffuseColor", F.Color3f).Set(Gf.Vec3f(*color)); s.CreateInput("roughness", F.Float).Set(rough); s.CreateInput("metallic", F.Float).Set(metal); s.CreateInput("clearcoat", F.Float).Set(coat)
    if emit: s.CreateInput("emissiveColor", F.Color3f).Set(Gf.Vec3f(*emit))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface"); return m
bind = lambda pr, m: UsdShade.MaterialBindingAPI.Apply(pr.GetPrim()).Bind(m)


def mesh(path, V, Fc, mat):
    m = UsdGeom.Mesh.Define(stage, path); m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in V])); m.CreateFaceVertexCountsAttr([len(f) for f in Fc])
    m.CreateFaceVertexIndicesAttr([int(i) for f in Fc for i in f]); m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True); bind(m, mat); return m


def letter_mesh(path, ch, mat, bevel=0.0016, r=0.0022):
    """the union of the collision boxes, with softened corners and a bevelled edge"""
    P = []
    for x, y, hx, hy, w in G.boxes(ch):
        c, s = math.cos(w), math.sin(w); P.append(Polygon([(x + c * i * hx - s * j * hy, y + s * i * hx + c * j * hy) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).buffer(1e-5))
    poly = unary_union(P).buffer(-r, quad_segs=5).buffer(2 * r, quad_segs=5).buffer(-r, quad_segs=5); poly = poly if poly.geom_type == "Polygon" else max(poly.geoms, key=lambda g: g.area)
    poly = shapely.geometry.polygon.orient(poly); V, Fc, h = [], [], G.THICK / 2; ins = []
    for ring in [poly.exterior, *poly.interiors]:
        q = np.array(ring.coords)[:-1]; keep = np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > 1e-5; q = q[keep]; t1, t2 = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
        nn = lambda t: np.c_[t[:, 1], -t[:, 0]] / np.linalg.norm(t, axis=1)[:, None]; nm = nn(t1) + nn(t2); nm /= np.linalg.norm(nm, axis=1)[:, None]; qi = q - bevel * nm; ins.append(qi); k, m0 = len(q), len(V)
        for z, ring_ in ((-h, qi), (-h + bevel, q), (h - bevel, q), (h, qi)): V += [(*u, z) for u in ring_]
        for L in range(3): Fc += [[m0 + L * k + i, m0 + L * k + (i + 1) % k, m0 + (L + 1) * k + (i + 1) % k, m0 + (L + 1) * k + i] for i in range(k)]
    for tri in shapely.constrained_delaunay_triangles(Polygon(ins[0], ins[1:])).geoms:
        c = list(tri.exterior.coords)[:3]
        if not tri.exterior.is_ccw: c = c[::-1]
        for z, o in ((h, c), (-h, c[::-1])): m0 = len(V); V += [(*u, z) for u in o]; Fc.append([m0, m0 + 1, m0 + 2])
    return mesh(path, V, Fc, mat)


def prim_box(path, c, s, mat):
    b = UsdGeom.Cube.Define(stage, path); b.CreateSizeAttr(1.); x = UsdGeom.Xformable(b); x.AddTranslateOp().Set(Gf.Vec3d(*c)); x.AddScaleOp().Set(Gf.Vec3f(*s)); bind(b, mat); return b


# ---- set ------------------------------------------------------------------------------------------------
red, green, gold, white = material("Red", (.62, .025, .035), .28, coat=.8), material("Green", (.015, .23, .085), .28, coat=.8), material("Gold", (.85, .52, .06), .25, coat=.8), material("Ivory", (.86, .82, .72), .3, coat=.6)
LOOK = {c: (red, green, gold, white)[k % 4] for k, c in enumerate(G.LETTERS)}; LOOK.update(H=red, A=green, P=gold, Y=red, O=gold, L=green, I=white, D=red, S=green)
top, edge, steel, black, floor, wall = material("Top", (.085, .092, .105), .55), material("Edge", (.33, .19, .09), .45), material("Steel", (.82, .83, .85), .22, 1.), material("Black", (.02, .02, .022), .35), material("Floor", (.10, .10, .11), .35), material("Wall", (.055, .065, .085), .9)
prim_box("/World/Table/Top", (.44, 0, -.012), (1.05, 1.62, .024), top); prim_box("/World/Table/Under", (.44, 0, -.045), (1.09, 1.66, .042), edge)
for i, (x, y) in enumerate(((-.03, -.75), (-.03, .75), (.91, -.75), (.91, .75))): prim_box(f"/World/Table/Leg{i}", (x, y, -.42), (.06, .06, .72), edge)
prim_box("/World/Floor", (0, 0, -.79), (14, 14, .02), floor); prim_box("/World/Wall", (-2.6, 0, 1.2), (.05, 14, 5), wall)
for s in (-1, 1): prim_box(f"/World/Mount{s+1}", (0, s * .32, -.004), (.2, .2, .012), steel)
def light(path, pos, look, w, h, inten, col):
    L = UsdLux.RectLight.Define(stage, path); L.CreateWidthAttr(w); L.CreateHeightAttr(h); L.CreateIntensityAttr(inten); L.CreateColorAttr(Gf.Vec3f(*col)); UsdGeom.Xformable(L).AddTransformOp().Set(cam_matrix(pos, look))
def cam_matrix(eye, tgt):
    e, t = Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, tgt)); up = Gf.Vec3d(0, 0, 1) if abs((t - e).GetNormalized()[2]) < .995 else Gf.Vec3d(-1, 0, 0)
    return Gf.Matrix4d().SetLookAt(e, t, up).GetInverse()
light("/World/L/Key", (1.6, -1.8, 2.3), (.4, 0, 0), 1.4, 1.0, 11000, (1., .93, .84)); light("/World/L/Fill", (1.4, 2.2, 1.8), (.4, 0, 0), 1.6, 1.2, 4500, (.80, .88, 1.)); light("/World/L/Rim", (-1.6, 0, 2.3), (.4, 0, .1), 2.4, .6, 6500, (1., .97, .92))
D = UsdLux.DomeLight.Define(stage, "/World/L/Dome"); D.CreateIntensityAttr(170); D.CreateColorAttr(Gf.Vec3f(.8, .87, 1.))
rng = np.random.default_rng(4)                                               # out-of-focus warm lights on the back wall
for i in range(46):
    c = [(1., .55, .2), (1., .25, .15), (.3, .9, .4), (1., .8, .45)][i % 4]; s = UsdGeom.Sphere.Define(stage, f"/World/Bokeh/s{i}"); s.CreateRadiusAttr(.017); y = -3.2 + 6.4 * i / 45
    UsdGeom.Xformable(s).AddTranslateOp().Set(Gf.Vec3d(-2.5, y, 1.02 + .16 * math.sin(i * .55) + .05 * rng.normal())); bind(s, material(f"Bulb{i}", (0, 0, 0), emit=[8 * u for u in c]))

# ---- actors ---------------------------------------------------------------------------------------------
def ops(pr):
    x = UsdGeom.Xformable(pr); x.ClearXformOpOrder(); x.SetResetXformStack(True); return x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "replay"), x.AddOrientOp(UsdGeom.XformOp.PrecisionFloat, "replay")
actors = []
for i, ch in enumerate(chars):
    X = UsdGeom.Xform.Define(stage, f"/World/Letters/L{i}"); letter_mesh(f"/World/Letters/L{i}/m", ch, LOOK[ch]); actors.append(ops(X))
usd = get_assets_root_path() + "/Isaac/Robots/UniversalRobots/ur5e/ur5e.usd"
for k in (0, 1):
    R = UsdGeom.Xform.Define(stage, f"/World/Arm{k}"); R.GetPrim().GetReferences().AddReference(usd); found = {}
    for pr in Usd.PrimRange(R.GetPrim()):
        if pr.IsA(UsdPhysics.Joint): pr.SetActive(False); continue
        for api in (UsdPhysics.ArticulationRootAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI):
            if pr.HasAPI(api): pr.RemoveAPI(api)
        if pr.GetName() in links and pr.GetName() not in found: found[pr.GetName()] = pr
    for L in links: actors.append(ops(found[L]))
    w = str(found["wrist_3_link"].GetPath())
    for nm, r, h, z, m in (("rod", G.PUSHER_R, .12, ROD - .06, steel), ("tip", G.PUSHER_R + .0004, .014, ROD - .007, red), ("holder", .026, .095, .055, black), ("cone", .017, .03, .115, black)):
        c = UsdGeom.Cylinder.Define(stage, f"{w}/{nm}"); c.CreateRadiusAttr(r); c.CreateHeightAttr(h); c.CreateAxisAttr("Z"); UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(0, 0, z)); bind(c, m)
QWXYZ = abs(rec[0, 0, 3]) > abs(rec[0, 0, 5]) and abs(rec[0, 0, 4]) < 1e-3 and abs(rec[0, 0, 5]) < 1e-3
def pose(f):
    f = float(np.clip(f, 0, T - 1)); i = int(f); j = min(i + 1, T - 1); w = f - i; A, B = rec[i], rec[j]
    for k, (t, o) in enumerate(actors):
        x = A[k, :3] * (1 - w) + B[k, :3] * w; q = A[k, 3:] * (1 - w) + B[k, 3:] * w * (1 if A[k, 3:] @ B[k, 3:] >= 0 else -1); q = q / np.linalg.norm(q); q = q if QWXYZ else q[[3, 0, 1, 2]]
        t.Set(Gf.Vec3d(*map(float, x))); o.Set(Gf.Quatf(*map(float, q)))

# ---- camera and shots -----------------------------------------------------------------------------------
cam = UsdGeom.Camera.Define(stage, "/World/Cam"); cam.CreateHorizontalApertureAttr(36.); cam.CreateVerticalApertureAttr(36. * a.height / a.width); cam.CreateClippingRangeAttr(Gf.Vec2f(.02, 50)); cam_op = UsdGeom.Xformable(cam).AddTransformOp()
fin = int(d["fin"][a.env]); END = (fin if fin > 0 else T // 6) / 10.0
SHOTS = json.load(open(a.shots)); ease = lambda u: u * u * (3 - 2 * u)
def set_cam(s, u):
    e = ease(u); mix = lambda x, y: np.array(x) * (1 - e) + np.array(y) * e; eye, look = mix(s["eye"][0], s["eye"][-1]), mix(s["look"][0], s["look"][-1]); cam_op.Set(cam_matrix(eye, look))
    cam.GetFocalLengthAttr().Set(float(s.get("focal", 35))); cam.GetFocusDistanceAttr().Set(float(np.linalg.norm(eye - look))); cam.GetFStopAttr().Set(float(s.get("fstop", 0)) * 100)
S = carb.settings.get_settings()
for key in ("/app/viewport/grid/enabled", "/persistent/app/viewport/grid/enabled", "/app/viewport/show/axis", "/persistent/app/viewport/displayOptions"): S.set(key, 0 if key.endswith("Options") else False)
for key, v in (("/rtx/rendermode", "PathTracing"), ("/rtx/pathtracing/spp", a.spp), ("/rtx/pathtracing/totalSpp", a.spp), ("/rtx/pathtracing/optixDenoiser/enabled", True), ("/rtx/pathtracing/maxBounces", 6), ("/rtx/post/tonemap/op", 6), ("/rtx/post/histogram/enabled", False), ("/rtx/post/tonemap/filmIso", 100.)): S.set(key, v)
rep.orchestrator.set_capture_on_play(False); rp = rep.create.render_product("/World/Cam", (a.width, a.height)); rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
pose(0); set_cam(SHOTS[0], 0)
for _ in range(40): app.update()
val = lambda x: END + float(x[3:] or 0) if isinstance(x, str) else float(x)   # "end-20" = 20 s before the phrase is finished
meta, k, t0 = [], 0, time.time(); total = sum(int(s["len"] * a.fps) for s in SHOTS)
for si, s in enumerate(SHOTS):
    if a.limit and k >= a.limit: break
    N = int(s["len"] * a.fps); A, B = val(s["t"][0]), val(s["t"][1])
    for i in ([N // 6, N * 5 // 6] if a.stills else range(N)):
        u = i / max(N - 1, 1); ts = A + (B - A) * u; pose(ts * FPS_REC); set_cam(s, u); t1 = time.time()
        for _ in range(3 if a.stills or i == 0 else 1): rep.orchestrator.step(delta_time=0.0, rt_subframes=1)      # the picture trails the scene by a frame, so repeat at cuts
        if a.timing: print(f"FRAME {k} {time.time()-t1:.2f}s", flush=True)
        Image.fromarray(rgb.get_data()[..., :3]).save(f"{a.out}/frames/{'s%d_%d' % (si, i) if a.stills else '%05d' % k}.png"); meta.append(dict(shot=si, t=ts, speed=(B - A) / s["len"])); k += 1
        if a.limit and k >= a.limit: break
        if k % 30 == 0: print(f"RENDER {k}/{total} {(time.time()-t0)/k:.2f} s/frame", flush=True)
json.dump(dict(fps=a.fps, end=END, frames=meta), open(a.out + "/meta.json", "w")); print("RENDER done", flush=True); app.close()
