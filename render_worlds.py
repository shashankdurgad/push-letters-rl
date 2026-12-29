"""Path-traced field of every training world. Each tile is one world: push the letter onto its glowing outline. The tile lights up when it lands.

    ./iso.sh render_worlds.py --run runs/wall.npz --plan wall.json --out renders/wall [--part 0/2] [--stills]
wall.json: {"cam": [[second, distance, elevation, heading], ...], "cuts": [{"len": 3, "stage": 0, "from": 1.0, "speed": 1.5}, ...]}
"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--plan", default="wall.json"); p.add_argument("--out", required=True); p.add_argument("--cols", type=int, default=160); p.add_argument("--part", default="0/1")
p.add_argument("--width", type=int, default=1920); p.add_argument("--height", type=int, default=1080); p.add_argument("--fps", type=int, default=30); p.add_argument("--spp", type=int, default=16); p.add_argument("--stills", action="store_true"); a = p.parse_args()
a.run, a.out = os.path.join(HERE, a.run), os.path.join(HERE, a.out); os.makedirs(a.out + "/frames", exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": a.width, "height": a.height})
import carb, omni.replicator.core as rep
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux, Vt
import glyphs as G
from stage import bind, cam_matrix, film, letter_mesh, light, material, mesh, new_stage, prim_box, quality
stage = new_stage(); d = np.load(a.run); PLAN = json.load(open(os.path.join(HERE, a.plan))); used = sorted({c["stage"] for c in PLAN["cuts"]}); REC = {s: (d[f"q{s}"].astype(np.float32), d[f"rod{s}"].astype(np.float32), d[f"good{s}"]) for s in used}
N, K = REC[used[0]][0].shape[1:3]; TILE = .66; rows = N // a.cols; mix = np.random.default_rng(4).permutation(N); lid = d["lid"][mix]; REC = {s: tuple(x[:, mix] for x in r) for s, r in REC.items()}      # shuffled, so the letters are not in alphabetical stripes
pal = [material("Red", (.70, .012, .022), .22, coat=.8), material("Green", (.006, .30, .09), .22, coat=.8), material("Gold", (.92, .52, .03), .22, coat=.8), material("Ivory", (.88, .85, .78), .25, coat=.6)]
grey, tile, ghost, steel, floor = material("Grey", (.075, .088, .115), .35), material("Tile", (.014, .018, .027), .32), material("Ghost", (0, 0, 0), .6, emit=(.10, .42, .85)), material("Steel", (.82, .83, .85), .42, .8), material("Floor", (.004, .005, .008), .8)
rim, win, winrim = material("Rim", (0, 0, 0), .5, emit=(.008, .10, .30)), material("Win", (.006, .07, .036), .32, emit=(.0012, .050, .024)), material("WinRim", (0, 0, 0), .5, emit=(.10, 2.0, .90))
org = np.array([((i // a.cols - (rows - 1) / 2) * TILE, (i % a.cols - (a.cols - 1) / 2) * TILE) for i in range(N)]); half = math.sqrt(.5); HOLD = 11
prim_box("/World/Floor", (0, 0, -.06), (400, 400, .02), floor)


class Many:
    """many copies of a few shapes, moved with one write per frame"""
    def __init__(self, name, protos, idx):
        self.I = UsdGeom.PointInstancer.Define(stage, f"/World/{name}"); self.I.CreateProtoIndicesAttr(Vt.IntArray([int(x) for x in idx])); self.pos, self.rot = self.I.CreatePositionsAttr(), self.I.CreateOrientationsAttr(); paths = []; self.n = len(idx)
        for k, make in enumerate(protos): P = f"/World/{name}/P{k}"; UsdGeom.Xform.Define(stage, P); make(P + "/m"); paths.append(P)
        self.I.CreatePrototypesRel().SetTargets(paths); self.turn(np.tile([1, 0, 0, 0], (self.n, 1)))
    def turn(self, q): self.rot.Set(Vt.QuathArray.FromNumpy(np.ascontiguousarray(np.asarray(q)[:, [1, 2, 3, 0]].astype(np.float16)))); return self          # stored as x y z w
    def set(self, p, q=None):
        self.pos.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(np.asarray(p, np.float32))))
        if q is not None: self.turn(q)
        return self


def ghost_letter(P, c): letter_mesh(P, c, ghost); UsdGeom.Xformable(stage.GetPrimAtPath(P)).AddScaleOp().Set(Gf.Vec3f(1, 1, .04))
def rod_shape(P): c = UsdGeom.Cylinder.Define(stage, P); c.CreateRadiusAttr(G.PUSHER_R); c.CreateHeightAttr(.10); c.CreateAxisAttr("Z"); bind(c, steel)
def frame(P, m, w):
    r = TILE * .475; V = [(s * x, t * x, 0) for x in (r, r - w) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; mesh(P, V, [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)], m)
turn = np.tile([half, 0, 0, half], (N, 1)); at = lambda z: np.c_[org, np.broadcast_to(z, N)]; one = [0] * N; slab = lambda m, h: lambda P: prim_box(P, (0, 0, 0), (TILE * .95, TILE * .95, h), m)
Many("Tiles", [slab(tile, .02)], one).set(at(-.01)); Many("Rims", [lambda P: frame(P, rim, .007)], one).set(at(.0006))
Many("Ghosts", [lambda P, c=c: ghost_letter(P, c) for c in G.LETTERS], lid).set(at(.0008), turn)
glows, rims = Many("Glow", [slab(win, .0202)], one), Many("WinRims", [lambda P: frame(P, winrim, .016)], one)
letters = Many("Letters", [lambda P, c=c, k=k: letter_mesh(P, c, pal[k % 4]) for k, c in enumerate(G.LETTERS)], lid)
blocks = Many("Blocks", [lambda P: prim_box(P, (0, 0, 0), (G.CELL_W, G.CELL_H, G.THICK), grey)], [0] * (N * (K - 1)))
rods = Many("Rods", [rod_shape], one)
S = UsdLux.DistantLight.Define(stage, "/World/L/Sun"); S.CreateIntensityAttr(900); S.CreateAngleAttr(6); S.CreateColorAttr(Gf.Vec3f(1., .92, .82)); UsdGeom.Xformable(S).AddTransformOp().Set(cam_matrix((3, -6, 6), (0, 0, 0)))
D = UsdLux.DomeLight.Define(stage, "/World/L/Dome"); D.CreateIntensityAttr(150); D.CreateColorAttr(Gf.Vec3f(.55, .75, 1.))
def lit(won): z = np.where(won, 0, .4); glows.set(at(-.01 - z)); rims.set(at(.0016 - z))
def pose(s, t):                                                               # training frame (x right, y up) -> scene (reader at +x): turn by 90 degrees
    Q, R, W = REC[s]; t = min(max(t, 0), len(Q) - 1.001); now = int(t); back = W[max(now - HOLD, 0):now + 1][::-1]; won = back.any(0)      # a finished world resets at once: hold its last picture while the tile is lit
    j = now - np.where(won, back.argmax(0), 0); u = np.where(won, 0, t - now)[:, None, None]; I = np.arange(N); q0, q1 = Q[j, I], Q[np.minimum(j + 1, len(Q) - 1), I]
    jump = (np.abs(q1[..., :2] - q0[..., :2]).max(-1) > .06).any(-1); u = np.where(jump[:, None, None], 0, u)                                 # never slide a world through its reset
    p = q0[..., :3] * (1 - u) + q1[..., :3] * u; f = np.sign((q0[..., 3:] * q1[..., 3:]).sum(-1, keepdims=True) + 1e-9); q = q0[..., 3:] * (1 - u) + q1[..., 3:] * u * f; q /= np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0); r = np.stack([w - z, x - y, y + x, z + w], -1) * half; o = org[:, None]
    P = np.stack([o[..., 0] - p[..., 1], o[..., 1] + p[..., 0], np.where((abs(p[..., :2]) > .30).any(-1), -1., p[..., 2])], -1)
    letters.set(P[:, 0], r[:, 0]); blocks.set(P[:, 1:].reshape(-1, 3), r[:, 1:].reshape(-1, 4))
    c = R[j, I] * (1 - u[:, 0]) + R[np.minimum(j + 1, len(R) - 1), I] * u[:, 0]; rods.set(np.c_[org[:, 0] - c[:, 1], org[:, 1] + c[:, 0], np.where((abs(c[:, :2]) > .31).any(-1), -1., c[:, 2] + .03)]); lit(won)
cam = UsdGeom.Camera.Define(stage, "/World/Cam"); cam.CreateHorizontalApertureAttr(36.); cam.CreateVerticalApertureAttr(36. * a.height / a.width); cam.CreateFocalLengthAttr(34.); cam.CreateClippingRangeAttr(Gf.Vec2f(.05, 400)); op = UsdGeom.Xformable(cam).AddTransformOp()
quality(a.spp); carb.settings.get_settings().set("/rtx/pathtracing/maxBounces", 3); rep.orchestrator.set_capture_on_play(False); rp = rep.create.render_product("/World/Cam", (a.width, a.height)); rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
C = np.array(PLAN["cam"], float); mid = org[(rows // 2) * a.cols + a.cols // 2]
def smooth(t, y):                                                             # monotone cubic through the camera keys
    x = C[:, 0]; h = np.diff(x); s = np.diff(y) / h; m = np.r_[s[0], [0 if s[i] * s[i + 1] <= 0 else 2 * s[i] * s[i + 1] / (s[i] + s[i + 1]) for i in range(len(s) - 1)], s[-1]]; i = int(np.clip(np.searchsorted(x, t, "right") - 1, 0, len(h) - 1)); u = np.clip((t - x[i]) / h[i], 0, 1)
    return (2 * u ** 3 - 3 * u ** 2 + 1) * y[i] + (u ** 3 - 2 * u ** 2 + u) * h[i] * m[i] + (3 * u ** 2 - 2 * u ** 3) * y[i + 1] + (u ** 3 - u ** 2) * h[i] * m[i + 1]
def view(sec):
    D_, el, az = math.exp(smooth(sec, np.log(C[:, 1]))), math.radians(smooth(sec, C[:, 2])), math.radians(smooth(sec, C[:, 3])); look = np.array([*mid, 0.]); op.Set(cam_matrix(look + D_ * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]), look))
plan = []
for ci, c in enumerate(PLAN["cuts"]):
    for i in range(round(c["len"] * a.fps)): plan.append(dict(n=len(plan), cut=ci, stage=c["stage"], t=(c["from"] + i / a.fps * c["speed"]) * 10, sec=len(plan) / a.fps, speed=c["speed"]))
W0 = {s: r[2] for s, r in REC.items()}
json.dump(dict(fps=a.fps, stages=json.loads(str(d["stages"])), frames=[{**{k: f[k] for k in ("cut", "stage", "t", "speed")}, "lit": int(W0[f["stage"]][max(int(f["t"]) - HOLD, 0):int(f["t"]) + 1].any(0).sum())} for f in plan]), open(a.out + "/meta.json", "w"))
part, parts = map(int, a.part.split("/")); ends = np.cumsum([0] + [round(c["len"] * a.fps) for c in PLAN["cuts"]]); todo = [plan[i] for i in sorted({int(x) for e0, e1 in zip(ends[:-1], ends[1:]) for x in (e0 + 8, e1 - 1)})] if a.stills else plan[len(plan) * part // parts:len(plan) * (part + 1) // parts]
test = dict(sec=0 if todo[0]["sec"] > 3 else 9, test=True)                     # a test picture with every tile lit, to measure the renderer's delay
pose(todo[0]["stage"], todo[0]["t"]); view(todo[0]["sec"]); t0 = time.time(); done = 0
for _ in range(40): app.update()
rep.orchestrator.step(delta_time=0.0, rt_subframes=1)                        # starts the capture pipeline; after this every app.update() delivers a frame
def show(f): lit(np.ones(N, bool)) if "test" in f else pose(f["stage"], f["t"])
def save(f, im):
    global done
    Image.fromarray(im).save(f"{a.out}/frames/{'s' if a.stills else ''}{f['n']:05d}.png"); done += 1
    if done % 30 == 0 or a.stills: print(f"RENDER {done}/{len(todo)} {(time.time()-t0)/done:.2f} s/frame", flush=True)
film(app, lambda: np.array(rgb.get_data(), copy=True)[..., :3], todo, show, lambda f: view(f["sec"]), save, test)
print("RENDER done", flush=True); app.close()
