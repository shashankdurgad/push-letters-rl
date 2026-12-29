"""Path-traced video of a recorded Isaac run. Poses are replayed; no physics runs here.

    ./iso.sh render.py --run runs/spell.npz --env 0 --out renders/v1 [--stills]
"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--env", type=int, default=0); p.add_argument("--out", default="renders/v1")
p.add_argument("--width", type=int, default=1920); p.add_argument("--height", type=int, default=1080); p.add_argument("--fps", type=int, default=30); p.add_argument("--spp", type=int, default=16)
p.add_argument("--stills", action="store_true"); p.add_argument("--limit", type=int, default=0, help="stop after this many frames"); p.add_argument("--part", default="0/1", help="k/n: render only the k-th of n equal parts, to split the work over machines"); p.add_argument("--shots", default=os.path.join(HERE, "shots.json")); a = p.parse_args()
a.run, a.out = os.path.join(HERE, a.run), os.path.join(HERE, a.out); os.makedirs(a.out + "/frames", exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": a.width, "height": a.height})
import omni.replicator.core as rep
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
from isaacsim.storage.native import get_assets_root_path
import shapely, shapely.affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union
import glyphs as G
from stage import bind, cam_matrix, film, letter_mesh, light, material, mesh, new_stage, ops, prim_box, quality
ROD = 0.24
d = np.load(a.run); rec = d["rec"][:, a.env]; chars = str(d["chars"]); links = [str(x) for x in d["links"]]; org = d["origin"][a.env]; FPS_REC = int(d["fps"]); n = len(chars)
rec = rec.copy(); rec[..., :3] -= org; T = len(rec)
stage = new_stage()



# ---- set ------------------------------------------------------------------------------------------------
red, green, gold, white = material("Red", (.66, .012, .022), .22, coat=.8), material("Green", (.006, .25, .075), .22, coat=.8), material("Gold", (.90, .50, .03), .22, coat=.8), material("Ivory", (.88, .85, .78), .25, coat=.6)
LOOK = {c: (red, green, gold, white)[k % 4] for k, c in enumerate(G.LETTERS)}; LOOK.update(H=red, A=green, P=gold, Y=red, O=gold, L=green, I=white, D=red, S=green)
top, edge, steel, black, floor, wall = material("Top", (.020, .024, .032), .30), material("Edge", (.012, .013, .016), .3), material("Steel", (.86, .87, .89), .32, 1.), material("Black", (.02, .02, .022), .35), material("Floor", (.012, .014, .018), .16), material("Wall", (.012, .016, .026), .7)
strip, tube, amber = material("Strip", (0, 0, 0), .5, emit=(.004, .22, .95)), material("Tube", (0, 0, 0), .5, emit=(.006, .30, 1.35)), material("Amber", (0, 0, 0), .5, emit=(1.5, .52, .10))
prim_box("/World/Table/Top", (.44, 0, -.012), (1.05, 1.62, .024), top); prim_box("/World/Table/Under", (.44, 0, -.052), (1.03, 1.60, .036), edge)
for i, (c, s_) in enumerate((((.44, .803, -.030), (1.03, .006, .006)), ((.44, -.803, -.030), (1.03, .006, .006)), ((.958, 0, -.030), (.006, 1.61, .006)), ((-.078, 0, -.030), (.006, 1.61, .006)))): prim_box(f"/World/Table/Glow{i}", c, s_, strip)
for i, (x, y) in enumerate(((-.03, -.75), (-.03, .75), (.91, -.75), (.91, .75))): prim_box(f"/World/Table/Leg{i}", (x, y, -.42), (.06, .06, .72), edge)
prim_box("/World/Floor", (0, 0, -.79), (40, 40, .02), floor); prim_box("/World/Wall", (-3.2, 0, 1.2), (.05, 40, 6), wall)
for i, (y, m, h) in enumerate(((-2.7, tube, 2.6), (-1.75, tube, 1.9), (-1.05, amber, 1.2), (1.05, amber, 1.2), (1.75, tube, 1.9), (2.7, tube, 2.6))): prim_box(f"/World/Tubes/T{i}", (-3.05, y, -.75 + h / 2), (.03, .03, h), m)
for s in (-1, 1): prim_box(f"/World/Mount{s+1}", (0, s * .32, -.004), (.2, .2, .012), steel)
light("/World/L/Key", (1.25, -1.7, 1.9), (.45, 0, 0), 1.0, .8, 17000, (1., .91, .80)); light("/World/L/Fill", (1.6, 2.0, 1.5), (.4, 0, 0), 1.4, 1.0, 4200, (.60, .78, 1.))
for s in (-1, 1): light(f"/World/L/Rim{s+1}", (-1.1, s * 1.7, 1.6), (.4, 0, .1), 1.2, .6, 6000, (.40, .68, 1.))
light("/World/L/Desk", (.62, -.30, .62), (0, 0, .02), .5, .10, 9000, (.88, .94, 1.))
D = UsdLux.DomeLight.Define(stage, "/World/L/Dome"); D.CreateIntensityAttr(55); D.CreateColorAttr(Gf.Vec3f(.6, .78, 1.))


def gb10(path, x, y, z=0., s=.150, h=.0505):
    """a plain model of the little computer the policy was trained on: a dark box with a honeycomb front, true to size"""
    case, comb, glow = material("Case", (.050, .051, .057), .32, .25), material("Comb", (.17, .175, .19), .32, .45), material("Glow", (0, 0, 0), .5, emit=(.002, .085, .33)); foot = .004; b = .0022
    sq = shapely.geometry.box(-s / 2, -s / 2, s / 2, s / 2).buffer(-.004).buffer(.004, quad_segs=6); ring = np.array(sq.exterior.coords)[:-1][::-1] if not sq.exterior.is_ccw else np.array(sq.exterior.coords)[:-1]; V, Fc, k = [], [], len(ring)
    for zz, f in ((foot, 1 - 2 * b / s), (foot + b, 1), (h - b, 1), (h, 1 - 2 * b / s)): V += [(x + q[0] * f - .0102, y + q[1] * f, z + zz) for q in ring]
    for L in range(3): Fc += [[L * k + i, L * k + (i + 1) % k, (L + 1) * k + (i + 1) % k, (L + 1) * k + i] for i in range(k)]
    Fc += [list(range(3 * k, 4 * k)), list(range(k))[::-1]]; mesh(path + "/Case", V, Fc, case); prim_box(path + "/Foot", (x, y, z + foot / 2), (s * .8, s * .8, foot), black)
    fx, w2, z0, z1 = x + s / 2 - .010, s / 2 - .0028, z + foot + .0026, z + h - .0026; prim_box(path + "/Back", (fx + .0004, y, (z0 + z1) / 2), (.0006, 2 * w2 - .005, z1 - z0 - .005), glow)
    plate = shapely.geometry.box(-w2, z0, w2, z1); p, holes = .0068, []; r = p / math.sqrt(3) * .86                 # hexagons in rows, one pitch apart
    for j in range(-1, 12):
        for i in range(-14, 15):
            u, v = (i + .5 * (j % 2)) * p, z0 + .0036 + j * p * .866; holes.append(Polygon([(u + r * math.sin(a), v + r * math.cos(a)) for a in np.arange(6) * math.pi / 3]))
    inner = shapely.geometry.box(-w2 + .0016, z0 + .0016, w2 - .0016, z1 - .0016); g = plate.difference(unary_union(holes).intersection(inner)); g = max(g.geoms, key=lambda q: q.area) if g.geom_type != "Polygon" else g; V, Fc = [], []; d0, d1 = fx + .001, fx + .0106
    for t in shapely.constrained_delaunay_triangles(g).geoms:
        c = list(t.exterior.coords)[:3]; c = c if t.exterior.is_ccw else c[::-1]; m = len(V); V += [(d1, y + q[0], q[1]) for q in c]; Fc.append([m, m + 1, m + 2])
    for ring in [g.exterior, *g.interiors]:
        q = np.array(ring.coords)
        for a_, b_ in zip(q[:-1], q[1:]): m = len(V); V += [(d0, y + a_[0], a_[1]), (d0, y + b_[0], b_[1]), (d1, y + b_[0], b_[1]), (d1, y + a_[0], a_[1])]; Fc.append([m, m + 1, m + 2, m + 3])
    mesh(path + "/Front", V, Fc, comb)
    f = os.path.join(HERE, "data/badge.json")                                     # optional raised lettering in the middle of the front: polygons one unit wide, not part of this repository
    if os.path.exists(f):
        satin = material("Satin", (.90, .91, .93), .34, .15, emit=(.045, .049, .056)); w, zc = .0282, (z0 + z1) / 2; V, Fc = [], []
        base = unary_union([Polygon(q[0], q[1:]) for q in json.load(open(f))]); base = shapely.affinity.scale(base, w, w, origin=(0, 0))
        for shp, a0, a1 in ((base, d1 - .002, d1 + .0009), (base.buffer(-.00022, join_style="mitre"), d1 + .0009, d1 + .0013)):       # a small step stands in for a bevel
            for g in getattr(shp, "geoms", [shp]):
                for t in shapely.constrained_delaunay_triangles(g).geoms:
                    c = list(t.exterior.coords)[:3]; c = c if t.exterior.is_ccw else c[::-1]; m = len(V); V += [(a1, y + q[0], zc + q[1]) for q in c]; Fc.append([m, m + 1, m + 2])
                for ring in [g.exterior, *g.interiors]:
                    q = np.array(ring.coords)
                    for a_, b_ in zip(q[:-1], q[1:]): m = len(V); V += [(a0, y + a_[0], zc + a_[1]), (a0, y + b_[0], zc + b_[1]), (a1, y + b_[0], zc + b_[1]), (a1, y + a_[0], zc + a_[1])]; Fc.append([m, m + 1, m + 2, m + 3])
        mesh(path + "/Badge", V, Fc, satin)
for k, y in enumerate((-.092, .092)): gb10(f"/World/GB10_{k}", -.005, y)

# ---- actors ---------------------------------------------------------------------------------------------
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
SHOTS = json.load(open(os.path.join(HERE, a.shots))); ease = lambda u: u * u * (3 - 2 * u)
def set_cam(s, u):                                                             # steady moves, so a cut never lands on a camera standing still
    e = ease(u) if s.get("ease") else u; mix = lambda x, y: np.array(x) * (1 - e) + np.array(y) * e; eye, look = mix(s["eye"][0], s["eye"][-1]), mix(s["look"][0], s["look"][-1]); cam_op.Set(cam_matrix(eye, look))
    cam.GetFocalLengthAttr().Set(float(s.get("focal", 35))); cam.GetFocusDistanceAttr().Set(float(np.linalg.norm(eye - (np.array(s["focus"]) if "focus" in s else look)))); cam.GetFStopAttr().Set(float(s.get("fstop", 0)) * 100)
quality(a.spp); rep.orchestrator.set_capture_on_play(False); rp = rep.create.render_product("/World/Cam", (a.width, a.height)); rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
pose(0); set_cam(SHOTS[0], 0)
for _ in range(40): app.update()
rep.orchestrator.step(delta_time=0.0, rt_subframes=1)                        # starts the capture pipeline; after this every app.update() delivers a frame
val = lambda x: END + float(x[3:] or 0) if isinstance(x, str) else float(x)   # "end-20" = 20 s before the phrase is finished
plan = []                                                                    # every frame of the film: number, shot, progress in the shot, time in the run
for si, s in enumerate(SHOTS):
    N = int(s["len"] * a.fps); A, B = val(s["t"][0]), val(s["t"][1])
    for i in range(N): u = i / max(N - 1, 1); plan.append(dict(n=len(plan), shot=si, i=i, u=u, t=A + (B - A) * u, speed=(B - A) / s["len"], still=i in (N // 6, N * 5 // 6)))
json.dump(dict(fps=a.fps, end=END, frames=[{k: f[k] for k in ("shot", "t", "speed")} for f in plan]), open(a.out + "/meta.json", "w"))
part, parts = map(int, a.part.split("/")); todo = [f for f in plan if f["still"]] if a.stills else plan[len(plan) * part // parts:len(plan) * (part + 1) // parts]; todo = todo[:a.limit or None]; t0 = time.time(); done = 0
def save(f, im):
    global done
    Image.fromarray(im).save(f"{a.out}/frames/" + (f"s{f['shot']}_{f['i']}.png" if a.stills else f"{f['n']:05d}.png")); done += 1
    if done % 30 == 0: print(f"RENDER {done}/{len(todo)} {(time.time()-t0)/done:.2f} s/frame", flush=True)
film(app, lambda: np.array(rgb.get_data(), copy=True)[..., :3], todo, lambda f: pose(f["t"] * FPS_REC), lambda f: set_cam(SHOTS[f["shot"]], f["u"]), save, max(plan, key=lambda f: abs(f["t"] - todo[0]["t"])))
print("RENDER done", flush=True); app.close()
