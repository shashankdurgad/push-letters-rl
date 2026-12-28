"""Path-traced wall of training worlds. Each tile is one world: push the letter onto its outline without disturbing the grey blocks.

    ./iso.sh render_worlds.py --run runs/worlds.npz --which after --out renders/worlds_after
"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--which", default="after"); p.add_argument("--out", required=True); p.add_argument("--cols", type=int, default=16); p.add_argument("--len", type=float, default=6.0); p.add_argument("--speed", type=float, default=2.0)
p.add_argument("--width", type=int, default=1920); p.add_argument("--height", type=int, default=1080); p.add_argument("--fps", type=int, default=30); p.add_argument("--spp", type=int, default=16); p.add_argument("--stills", action="store_true"); a = p.parse_args()
a.run, a.out = os.path.join(HERE, a.run), os.path.join(HERE, a.out); os.makedirs(a.out + "/frames", exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": a.width, "height": a.height})
import omni.replicator.core as rep
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux, Vt
import glyphs as G
from stage import bind, cam_matrix, letter_mesh, light, material, new_stage, prim_box, quality
stage = new_stage(); d = np.load(a.run); Q, R, W, lid = d[a.which + "_q"], d[a.which + "_rod"], d[a.which + "_good"], d["lid"]; N, K = Q.shape[1], Q.shape[2]; TILE = .66; rows = N // a.cols
pal = [material("Red", (.62, .025, .035), .28, coat=.8), material("Green", (.015, .23, .085), .28, coat=.8), material("Gold", (.85, .52, .06), .25, coat=.8), material("Ivory", (.86, .82, .72), .3, coat=.6)]
grey, tile, ghost, win, steel, floor = material("Grey", (.20, .22, .25), .5), material("Tile", (.075, .082, .095), .6), material("Ghost", (.20, .24, .30), .6), material("Win", (.02, .30, .12), .6, emit=(.02, .55, .2)), material("Steel", (.82, .83, .85), .22, 1.), material("Floor", (.02, .02, .025), .8)
org = np.array([((i // a.cols - (rows - 1) / 2) * TILE, (i % a.cols - (a.cols - 1) / 2) * TILE) for i in range(N)]); half = math.sqrt(.5)
prim_box("/World/Floor", (0, 0, -.05), (60, 60, .02), floor)


class Many:
    """many copies of a few shapes, moved with one write per frame"""
    def __init__(self, name, protos, idx):
        self.I = UsdGeom.PointInstancer.Define(stage, f"/World/{name}"); self.I.CreateProtoIndicesAttr(Vt.IntArray([int(x) for x in idx])); self.pos, self.rot = self.I.CreatePositionsAttr(), self.I.CreateOrientationsAttr(); paths = []
        for k, make in enumerate(protos): P = f"/World/{name}/P{k}"; UsdGeom.Xform.Define(stage, P); make(P + "/m"); paths.append(P)
        self.I.CreatePrototypesRel().SetTargets(paths)
    def set(self, p, q=None):
        p = np.asarray(p, np.float32); q = np.tile([1, 0, 0, 0], (len(p), 1)) if q is None else q
        self.pos.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p))); self.rot.Set(Vt.QuathArray([Gf.Quath(*map(float, r)) for r in q]))


def ghost_letter(P, c): letter_mesh(P, c, ghost); UsdGeom.Xformable(stage.GetPrimAtPath(P)).AddScaleOp().Set(Gf.Vec3f(1, 1, .04))
def rod_shape(P): c = UsdGeom.Cylinder.Define(stage, P); c.CreateRadiusAttr(G.PUSHER_R); c.CreateHeightAttr(.10); c.CreateAxisAttr("Z"); bind(c, steel)
turn = np.tile([half, 0, 0, half], (N, 1)); at = lambda z: np.c_[org, np.full(N, z)]
Many("Tiles", [lambda P: prim_box(P, (0, 0, 0), (TILE * .95, TILE * .95, .02), tile)], [0] * N).set(at(-.01))
Many("Ghosts", [lambda P, c=c: ghost_letter(P, c) for c in G.LETTERS], lid).set(at(.0008), turn)
glows = Many("Glow", [lambda P: prim_box(P, (0, 0, 0), (TILE * .95, TILE * .95, .0202), win)], [0] * N)
letters = Many("Letters", [lambda P, c=c, k=k: letter_mesh(P, c, pal[k % 4]) for k, c in enumerate(G.LETTERS)], lid)
blocks = Many("Blocks", [lambda P: prim_box(P, (0, 0, 0), (G.CELL_W, G.CELL_H, G.THICK), grey)], [0] * (N * (K - 1)))
rods = Many("Rods", [rod_shape], [0] * N)
light("/World/L/Key", (4, -7, 8), (0, 0, 0), 5, 4, 9000, (1., .93, .84)); light("/World/L/Fill", (5, 8, 7), (0, 0, 0), 6, 5, 1900, (.8, .88, 1.)); D = UsdLux.DomeLight.Define(stage, "/World/L/Dome"); D.CreateIntensityAttr(420); D.CreateColorAttr(Gf.Vec3f(.8, .87, 1.))
def pose(t):                                                                  # training frame (x right, y up) -> scene (reader at +x): turn by 90 degrees
    t = min(max(t, 0), len(Q) - 1.001); j = int(t); u = np.where(W[j], 0, t - j)[:, None, None]; q0, q1 = Q[j], Q[min(j + 1, len(Q) - 1)]
    p = q0[..., :3] * (1 - u) + q1[..., :3] * u; f = np.sign((q0[..., 3:] * q1[..., 3:]).sum(-1, keepdims=True) + 1e-9); q = q0[..., 3:] * (1 - u) + q1[..., 3:] * u * f; q /= np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0); r = np.stack([w - z, x - y, y + x, z + w], -1) * half; o = org[:, None]
    P = np.stack([o[..., 0] - p[..., 1], o[..., 1] + p[..., 0], np.where((abs(p[..., :2]) > .30).any(-1), -1., p[..., 2])], -1)
    letters.set(P[:, 0], r[:, 0]); blocks.set(P[:, 1:].reshape(-1, 3), r[:, 1:].reshape(-1, 4))
    c = R[j] * (1 - u[:, 0]) + R[min(j + 1, len(R) - 1)] * u[:, 0]; rods.set(np.c_[org[:, 0] - c[:, 1], org[:, 1] + c[:, 0], np.where((abs(c[:, :2]) > .31).any(-1), -1., c[:, 2] + .03)])
    glows.set(at(-.01) - np.c_[np.zeros((N, 2)), np.where(W[max(j - 4, 0):j + 1].any(0), 0, .03)])
cam = UsdGeom.Camera.Define(stage, "/World/Cam"); cam.CreateHorizontalApertureAttr(36.); cam.CreateVerticalApertureAttr(36. * a.height / a.width); cam.CreateFocalLengthAttr(34.); cam.CreateClippingRangeAttr(Gf.Vec2f(.05, 100)); op = UsdGeom.Xformable(cam).AddTransformOp()
quality(a.spp); rep.orchestrator.set_capture_on_play(False); rp = rep.create.render_product("/World/Cam", (a.width, a.height)); rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
M = int(a.len * a.fps); t0 = time.time()
def view(u):                                                                  # start close on a few worlds, pull back to all of them
    e = u * u * (3 - 2 * u); eye = np.array([1.55, -.2, 1.35]) * (1 - e) + np.array([6.4, 0, 6.3]) * e; look = np.array([.25, 0, 0]) * (1 - e) + np.array([.35, 0, 0]) * e; op.Set(cam_matrix(eye, look))
pose(0); view(0)
for _ in range(40): app.update()
rep.orchestrator.step(delta_time=0.0, rt_subframes=1)                        # starts the capture pipeline; after this every app.update() delivers a frame
for n, i in enumerate([0, M // 2, M - 1] if a.stills else range(M)):
    pose(i / a.fps * a.speed * 10); view(i / (M - 1))
    for _ in range(4 if a.stills or i == 0 else 1): app.update()
    Image.fromarray(np.array(rgb.get_data(), copy=True)[..., :3]).save(f"{a.out}/frames/{'s%d' % n if a.stills else '%05d' % i}.png")
    if n % 30 == 0: print(f"RENDER {n}/{M} {(time.time()-t0)/(n+1):.2f} s/frame", flush=True)
print("RENDER done", flush=True); app.close()
