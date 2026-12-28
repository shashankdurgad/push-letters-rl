"""Labelled camera pictures for the letter finder: random blocks, colours, lights and arm poses, rendered in Isaac Sim.

    ./iso.sh make_images.py --num_envs 24 --count 12000 --viz none --out runs/img0
"""
import argparse, math, os, sys, time
import numpy as np, torch
from shapely import affinity
from shapely.geometry import box
from shapely.ops import unary_union
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser(); p.add_argument("--num_envs", type=int, default=24); p.add_argument("--count", type=int, default=12000); p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default="runs/img0"); add_launcher_args(p); a = p.parse_args()
a.enable_cameras = True; a.out = os.path.join(HERE, a.out)
import isaaclab.sim as sim_utils
import glyphs as G
from scene import HZ, Table
from speller import BASES, HOME, INNER, REACH, U_LIM, V_HI, V_LO, layout
from vision import GH, GW, rectify, warp_grid
rng = np.random.default_rng(a.seed)
SHAPE = [unary_union([affinity.translate(affinity.rotate(box(-hx, -hy, hx, hy), w, use_radians=True), x, y) for x, y, hx, hy, w in G.boxes(c)]) for c in G.LETTERS]


def outline(i, q):
    c, s = math.cos(q[2]), math.sin(q[2]); return affinity.affine_transform(SHAPE[i], [c, -s, s, c, q[0], q[1]])


def blocks(n):
    """a random table: some letters in tidy rows, the rest scattered, some pushed right up against each other"""
    tight = rng.random() < .6; polys = []
    P = np.full((n, 3), np.nan); k = rng.integers(8, 19); ids = rng.permutation(n)[:k]; done = []
    slots = layout(("ABCDEFGHI"[:rng.integers(3, 10)], "ABCDEFGHI"[:rng.integers(3, 10)]))[1]; slots = slots[rng.permutation(len(slots))][:rng.integers(0, len(slots) + 1)]; tidy = rng.uniform(0, 1) ** 2
    for j, i in enumerate(ids):
        for _ in range(80):
            if j < len(slots): q = np.r_[slots[j] + rng.normal(0, .010 * tidy, 2), rng.normal(0, .25 * tidy) + (math.pi if G.LETTERS[i] in G.SYMMETRIC and rng.random() < .5 else 0)]
            elif tight and done and rng.random() < .6: q = np.r_[done[rng.integers(len(done))][:2] + rng.normal(0, .045, 2), rng.uniform(-math.pi, math.pi)]      # next to another block
            else: q = np.r_[rng.uniform(-.62, .62), rng.uniform(-.36, .26), rng.uniform(-math.pi, math.pi)]
            o = outline(i, q)
            if abs(q[0]) < .64 and -.39 < q[1] < .27 and all(np.hypot(*(q[:2] - z[:2])) > .09 or o.distance(y) > .0004 for z, y in zip(done, polys)): done.append(q); polys.append(o); P[i] = q; break
            if j < len(slots): break
    return P


def rods(P):
    """arms anywhere they may go, often right beside a block"""
    R = np.zeros((2, 3))
    for k in (0, 1):
        for _ in range(100):
            q = P[~np.isnan(P[:, 0])]; c = q[rng.integers(len(q))][:2] + rng.normal(0, .05, 2) if rng.random() < .7 else np.array([rng.uniform(-.65, .65), rng.uniform(-.4, .24)])
            if rng.random() < .1: c = HOME[k] + rng.normal(0, .01, 2)
            lo, hi = (-U_LIM, INNER) if k == 0 else (-INNER, U_LIM)
            if lo < c[0] < hi and V_LO < c[1] < V_HI and np.linalg.norm(c - BASES[k]) < REACH and (k == 0 or c[0] - R[0, 0] > .2): break
        else: c = HOME[k]
        R[k] = [*c, rng.choice([.022, .066, rng.uniform(.022, .066)])]
    return R


def main(cfg):
    from pxr import Gf, UsdGeom
    n, E = 26, a.num_envs; T = Table(cfg, G.LETTERS, E, cameras=True); st = sim_utils.get_current_stage() if hasattr(sim_utils, "get_current_stage") else __import__("omni.usd").usd.get_context().get_stage()
    cubes = [[[UsdGeom.Cube(st.GetPrimAtPath(f"/World/envs/env_{e}/L{i}/b{b}")) for b in range(len(G.boxes(G.LETTERS[i])))] for i in range(n)] for e in range(E)]
    dome, sun = st.GetPrimAtPath("/World/light"), st.GetPrimAtPath("/World/sun"); grid = warp_grid(T.D if "cuda" in T.D else "cuda")
    M = math.ceil(a.count / E); X = np.lib.format.open_memmap(a.out + "_x.npy", "w+", np.uint8, (M * E, 6, GH, GW)); Q = np.zeros((M * E, n, 3), np.float32); t0 = time.time()
    rod = np.repeat(np.c_[HOME, [.066, .066]][None], E, 0); T.settle(rod, 200)
    for m in range(M):
        P = np.stack([blocks(n) for _ in range(E)]); rod = np.stack([rods(P[e]) for e in range(E)]); T.place(P)
        T.settle(rod, 14); T.place(P)                                     # approximate arm poses are fine here; blocks go back where the label says
        for e in range(E):
            pal = rng.random((4, 3)) if rng.random() < .5 else np.array([(.80, .08, .10), (.05, .42, .20), (.93, .70, .12), (.93, .92, .88)]) * rng.uniform(.7, 1.05)
            for i in range(n):
                if not np.isnan(P[e, i, 0]):
                    c = Gf.Vec3f(*map(float, np.clip(pal[rng.integers(4)] + rng.normal(0, .04, 3), .02, 1)))
                    for u in cubes[e][i]: u.GetDisplayColorAttr().Set([c])
        dome.GetAttribute("inputs:intensity").Set(float(rng.uniform(350, 1700))); sun.GetAttribute("inputs:intensity").Set(float(rng.uniform(0, 1800)))
        for _ in range(3): T.sim.render()
        T.s.update(0.0); pose, _ = T.poses(); pose[np.isnan(P)] = np.nan
        for c in T.cams: T.s[c].update(1.0, force_recompute=True)
        r = rectify(T.images().to(grid.device), grid); X[m * E:(m + 1) * E] = (r * 255).round().byte().cpu().numpy(); Q[m * E:(m + 1) * E] = pose
        if m == 0:
            from PIL import Image
            im = T.images()[0].permute(0, 2, 3, 1).cpu().numpy(); Image.fromarray(np.vstack([im[0], im[1]])).save(a.out + "_cams.png"); Image.fromarray(np.vstack([X[0][:3].transpose(1, 2, 0), X[0][3:].transpose(1, 2, 0)])).save(a.out + "_top.png")
        if m % 20 == 0: print(f"IMAGES {(m+1)*E}/{M*E} {(m+1)*E/(time.time()-t0):.1f}/s", flush=True)
    X.flush(); np.savez(a.out + ".npz", pose=Q, cls=np.tile(np.arange(n), (M * E, 1))); print("IMAGES done", flush=True)


cfg = sim_utils.SimulationCfg(dt=1 / HZ, device=a.device)
with launch_simulation(cfg, a): main(cfg)
