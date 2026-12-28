"""Path-traced wall of training worlds. Each tile is one world: push the letter onto its outline without disturbing the grey blocks.

    ./iso.sh render_worlds.py --run runs/worlds.npz --which after --out renders/worlds_after
"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--which", default="after"); p.add_argument("--out", required=True); p.add_argument("--cols", type=int, default=16); p.add_argument("--len", type=float, default=6.0); p.add_argument("--speed", type=float, default=2.0)
p.add_argument("--width", type=int, default=1920); p.add_argument("--height", type=int, default=1080); p.add_argument("--fps", type=int, default=30); p.add_argument("--spp", type=int, default=32); p.add_argument("--stills", action="store_true"); a = p.parse_args()
a.run, a.out = os.path.join(HERE, a.run), os.path.join(HERE, a.out); os.makedirs(a.out + "/frames", exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": a.width, "height": a.height})
import omni.replicator.core as rep
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux
import glyphs as G
from stage import bind, cam_matrix, letter_mesh, light, material, new_stage, ops, prim_box, quality
stage = new_stage(); d = np.load(a.run); Q, R, W, lid = d[a.which + "_q"], d[a.which + "_rod"], d[a.which + "_good"], d["lid"]; N, K = Q.shape[1], Q.shape[2]; TILE = .66; rows = N // a.cols
pal = [material("Red", (.62, .025, .035), .28, coat=.8), material("Green", (.015, .23, .085), .28, coat=.8), material("Gold", (.85, .52, .06), .25, coat=.8), material("Ivory", (.86, .82, .72), .3, coat=.6)]
grey, tile, ghost, win, steel, floor = material("Grey", (.20, .22, .25), .5), material("Tile", (.075, .082, .095), .6), material("Ghost", (.20, .24, .30), .6), material("Win", (.02, .30, .12), .6, emit=(.02, .55, .2)), material("Steel", (.82, .83, .85), .22, 1.), material("Floor", (.02, .02, .025), .8)
org = np.array([((i // a.cols - (rows - 1) / 2) * TILE, (i % a.cols - (a.cols - 1) / 2) * TILE) for i in range(N)]); worlds = []
prim_box("/World/Floor", (0, 0, -.05), (60, 60, .02), floor)
for i in range(N):
    P = f"/World/W{i}"; x, y = org[i]; prim_box(P + "/tile", (x, y, -.01), (TILE * .95, TILE * .95, .02), tile); glow = prim_box(P + "/glow", (x, y, -.0095), (TILE * .95, TILE * .95, .0202), win); UsdGeom.Imageable(glow).MakeInvisible()
    ch = G.LETTERS[lid[i]]; g = UsdGeom.Xform.Define(stage, P + "/goal"); letter_mesh(P + "/goal/m", ch, ghost); o = ops(g); UsdGeom.Xformable(g).AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1, 1, .04)); o[0].Set(Gf.Vec3d(x, y, .0008)); o[1].Set(Gf.Quatf(math.sqrt(.5), 0, 0, math.sqrt(.5)))
    A = []; X = UsdGeom.Xform.Define(stage, P + "/letter"); letter_mesh(P + "/letter/m", ch, pal[lid[i] % 4]); A.append(ops(X))
    for k in range(1, K):
        X = UsdGeom.Xform.Define(stage, f"{P}/o{k}"); prim_box(f"{P}/o{k}/b", (0, 0, 0), (G.CELL_W, G.CELL_H, G.THICK), grey); A.append(ops(X))
    c = UsdGeom.Cylinder.Define(stage, P + "/rod"); c.CreateRadiusAttr(G.PUSHER_R); c.CreateHeightAttr(.10); c.CreateAxisAttr("Z"); bind(c, steel); worlds.append((A, ops(c), UsdGeom.Imageable(glow)))
light("/World/L/Key", (4, -7, 8), (0, 0, 0), 5, 4, 5200, (1., .93, .84)); light("/World/L/Fill", (5, 8, 7), (0, 0, 0), 6, 5, 1900, (.8, .88, 1.)); D = UsdLux.DomeLight.Define(stage, "/World/L/Dome"); D.CreateIntensityAttr(260); D.CreateColorAttr(Gf.Vec3f(.8, .87, 1.))
half = math.sqrt(.5)
def pose(t):                                                                  # training frame (x right, y up) -> scene (reader at +x): turn by 90 degrees
    t = min(max(t, 0), len(Q) - 1.001); j = int(t); w = t - j
    for i, (A, rod, glow) in enumerate(worlds):
        ox, oy = org[i]; jump = W[j, i]; u = 0 if jump else w
        for k, (tr, ro) in enumerate(A):
            q0, q1 = Q[j, i, k], Q[min(j + 1, len(Q) - 1), i, k]; q = q0 * (1 - u) + q1 * u * np.r_[1, 1, 1, [1 if q0[3:] @ q1[3:] >= 0 else -1] * 4]; h = q[3:] / np.linalg.norm(q[3:]); out = abs(q[0]) > .31 or abs(q[1]) > .31
            tr.Set(Gf.Vec3d(float(ox - q[1]), float(oy + q[0]), -1. if out else float(q[2]))); r = Gf.Quatf(half, 0, 0, half) * Gf.Quatf(*map(float, h)); ro.Set(r)
        r = R[j, i] * (1 - u) + R[min(j + 1, len(R) - 1), i] * u; out = abs(r[0]) > .32 or abs(r[1]) > .32; rod[0].Set(Gf.Vec3d(float(ox - r[1]), float(oy + r[0]), -1. if out else float(r[2] - .02 + .05)))
        won = W[max(j - 4, 0):j + 1, i].any(); glow.MakeVisible() if won else glow.MakeInvisible()
cam = UsdGeom.Camera.Define(stage, "/World/Cam"); cam.CreateHorizontalApertureAttr(36.); cam.CreateVerticalApertureAttr(36. * a.height / a.width); cam.CreateFocalLengthAttr(34.); cam.CreateClippingRangeAttr(Gf.Vec2f(.05, 100)); op = UsdGeom.Xformable(cam).AddTransformOp()
quality(a.spp); rep.orchestrator.set_capture_on_play(False); rp = rep.create.render_product("/World/Cam", (a.width, a.height)); rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
M = int(a.len * a.fps); t0 = time.time()
def view(u):                                                                  # start close on a few worlds, pull back to all of them
    e = u * u * (3 - 2 * u); eye = np.array([1.55, -.2, 1.35]) * (1 - e) + np.array([6.4, 0, 6.3]) * e; look = np.array([.25, 0, 0]) * (1 - e) + np.array([.35, 0, 0]) * e; op.Set(cam_matrix(eye, look))
pose(0); view(0)
for _ in range(40): app.update()
for n, i in enumerate([0, M // 2, M - 1] if a.stills else range(M)):
    pose(i / a.fps * a.speed * 10); view(i / (M - 1))
    for _ in range(3 if a.stills or i == 0 else 1): rep.orchestrator.step(delta_time=0.0, rt_subframes=1)
    Image.fromarray(rgb.get_data()[..., :3]).save(f"{a.out}/frames/{'s%d' % n if a.stills else '%05d' % i}.png")
    if n % 30 == 0: print(f"RENDER {n}/{M} {(time.time()-t0)/(n+1):.2f} s/frame", flush=True)
print("RENDER done", flush=True); app.close()
