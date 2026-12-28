"""Turns "push one letter" into "spell the phrase": slots, paths, two-arm sequencing, retries.

Works in the reader's frame: u = right, v = up (as the finished text is read), metres. The policy sees each job
relative to its target, so this file only decides *what* to push *where*, and with which arm.
"""
import heapq, math
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
import glyphs as G
from core import NOBS, Z_UP, V_UP, VZ, build_obs, hover_jitter, rod_target

U_LIM, V_LO, V_HI = 0.68, -0.42, 0.25            # where a rod may go
FENCE = np.array([[-0.60, -0.33], [0.60, 0.14]])  # letters are never pushed further out than this
SEP = 0.22                                       # arms keep their rods at least this far apart sideways
HOME = np.array([[-0.50, 0.12], [0.50, 0.12]])
PLACED, LOST = (0.0055, math.radians(4.5)), (0.0085, math.radians(7))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def layout(lines):
    chars, slots = [], []
    for r, w in enumerate(lines):
        for k, c in enumerate(w):
            chars.append(c); slots.append(((k - (len(w) - 1) / 2) * G.PITCH, -r * G.ROW_PITCH))
    return "".join(chars), np.array(slots)


def jumble(n, slots, rng, tries=4000):
    """Random poses all over the table, outside the word area."""
    lo, hi = slots.min(0) - [0.075, 0.085], slots.max(0) + [0.075, 0.085]
    while True:
        P = []
        for _ in range(tries):
            p = np.array([rng.uniform(-0.58, 0.58), rng.uniform(-0.30, 0.11)])
            if (lo < p).all() and (p < hi).all():
                continue
            if all(np.linalg.norm(p - q) > 0.095 for q in P):
                P.append(p)
            if len(P) == n:
                return np.column_stack([np.array(P), rng.uniform(-math.pi, math.pi, n)])


def rect_dist(p, c, yaw):
    """distance from points p (...,2) to 50x70 rectangles at c, yaw"""
    d = p - c; cs, sn = np.cos(yaw), np.sin(yaw)
    x, y = np.abs(cs * d[..., 0] + sn * d[..., 1]), np.abs(-sn * d[..., 0] + cs * d[..., 1])
    return np.hypot(np.maximum(x - G.CELL_W / 2, 0), np.maximum(y - G.CELL_H / 2, 0))


class Grid:
    RES = 0.012
    def __init__(self):
        self.u, self.v = np.arange(-0.62, 0.621, self.RES), np.arange(-0.34, 0.161, self.RES)
        self.pts = np.stack(np.meshgrid(self.u, self.v, indexing="ij"), -1)

    def cost(self, pose, skip):
        c = np.ones(self.pts.shape[:2])
        for j, (x, y, a) in enumerate(pose):
            if j != skip:
                c += 25 * np.clip((0.046 - rect_dist(self.pts, np.array([x, y]), a)) / 0.046, 0, 1)
        return c

    def idx(self, p):
        return (int(np.clip(round((p[0] - self.u[0]) / self.RES), 0, len(self.u) - 1)), int(np.clip(round((p[1] - self.v[0]) / self.RES), 0, len(self.v) - 1)))

    def path(self, pose, skip, goal):
        C, s, g = self.cost(pose, skip), self.idx(pose[skip]), self.idx(goal)
        D = np.full(C.shape, np.inf); D[g] = 0; prev = {}; H = [(0, g)]
        while H:
            d, n = heapq.heappop(H)
            if n == s: break
            if d > D[n]: continue
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    if not du and not dv: continue
                    m = (n[0] + du, n[1] + dv)
                    if 0 <= m[0] < C.shape[0] and 0 <= m[1] < C.shape[1]:
                        e = d + math.hypot(du, dv) * C[m]
                        if e < D[m]: D[m] = e; prev[m] = n; heapq.heappush(H, (e, m))
        P = [s]
        while P[-1] != g: P.append(prev[P[-1]])
        return np.array([self.pts[i] for i in P]), D[s] * self.RES, C


class Speller:
    def __init__(self, actor, lines=("HAPPY", "HOLIDAYS"), seed=0, log=None):
        self.actor, self.rng, self.log = actor, np.random.default_rng(seed), log or (lambda s: None)
        self.chars, self.slots = layout(lines); self.n = len(self.chars)
        self.boxes = torch.tensor(np.stack([G.padded_boxes(c) for c in self.chars]), dtype=torch.float)
        self.onehot = torch.nn.functional.one_hot(torch.tensor([G.LETTERS.index(c) for c in self.chars]), len(G.LETTERS)).float()
        self.sym = np.array([c in G.SYMMETRIC for c in self.chars])
        self.grid, self.job, self.slot_of, self.placed = Grid(), [None, None], None, np.zeros(self.n, bool)
        self.miss = []; self.prio, self.t, self.fails = 0, 0, np.zeros(self.n, int); self.stats = dict(jobs=0, timeouts=0, yields=0)

    # ---- what is where -----------------------------------------------------------------------------------
    def gyaw(self, i, yaw):
        return math.pi if self.sym[i] and abs(wrap(yaw)) > math.pi / 2 else 0.0

    def err(self, i, pose):
        s = self.slots[self.slot_of[i]]
        return np.hypot(*(pose[i, :2] - s)), abs(wrap(pose[i, 2] - self.gyaw(i, pose[i, 2])))

    def assign(self, pose):
        self.slot_of = np.zeros(self.n, int)
        for c in set(self.chars):
            I = [i for i in range(self.n) if self.chars[i] == c]
            cost = np.linalg.norm(pose[I][:, None, :2] - self.slots[I][None], axis=-1) + 0.3 * (np.sign(pose[I][:, None, 0]) != np.sign(self.slots[I][None, :, 0]))
            r, k = linear_sum_assignment(cost)
            for a, b in zip(r, k): self.slot_of[I[a]] = I[b]

    def refresh(self, pose):
        for i in range(self.n):
            d, a = self.err(i, pose); lim = LOST if self.placed[i] else PLACED
            self.placed[i] = d < lim[0] and a < lim[1]

    # ---- choosing work -----------------------------------------------------------------------------------
    def pick(self, a, pose):
        """Best next job for arm a (0 = left of the reader, 1 = right)."""
        sg = -1 if a == 0 else 1
        busy = {j["i"] for j in self.job if j}
        best = None
        for i in range(self.n):
            if self.placed[i] or i in busy: continue
            u, s = pose[i, 0], self.slots[self.slot_of[i]]
            hand = s[0] * sg < -0.05                                      # belongs to the other side: push to the middle, hand over
            if u * sg < (-0.02 if hand else -0.14): continue              # the other arm's side
            row, inner = -s[1] / G.ROW_PITCH, abs(s[0])
            score = (0 if hand else 0.25) + 0.9 * row + 0.5 * inner + 0.3 * np.linalg.norm(pose[i, :2] - s) + 0.35 * self.fails[i]
            other = self.job[1 - a]
            if other:                                                     # work well away from the other arm if possible
                mine = [s[0], u] if not hand else [0.0, u]; his = [other["u"], pose[other["i"], 0]]
                gap = (min(his) - max(mine)) if a == 0 else (min(mine) - max(his))
                if gap < SEP + 0.04: continue                             # wait rather than crowd the other arm
            if best is None or score < best[0]: best = (score, i, hand)
        if best is None: return None
        _, i, hand = best
        s = self.slots[self.slot_of[i]].copy()
        if hand:                                                          # a clear spot on the other side of the middle
            C = self.grid.cost(pose, i); P = self.grid.pts
            ok = (P[..., 0] * -sg > 0.055) & (P[..., 0] * -sg < 0.12) & (C < 1.5) & ((P[..., 1] < self.slots[:, 1].min() - 0.09) | (P[..., 1] > 0.09))
            if ok.any():
                K = np.argwhere(ok); k = K[np.linalg.norm(P[ok] - pose[i, :2], axis=-1).argmin()]; s = P[tuple(k)].copy()
            else:
                hand = False
        self.stats["jobs"] += 1
        self.log(f"t={self.t/10:.1f}s arm{a} {'hands over' if hand else 'places'} {self.chars[i]}{i}")
        return dict(i=i, dst=s, hand=hand, u=s[0], tries=0, sub=None)

    def subgoal(self, j, pose):
        i, dst = j["i"], j["dst"]; p = pose[i, :2]
        path, _, C = self.grid.path(pose, i, dst)
        def clear(q):
            m = max(int(np.linalg.norm(q - p) / 0.006), 1); L = p + (q - p) * np.linspace(0, 1, m + 1)[:, None]
            return max(C[self.grid.idx(x)] for x in L)
        worst = max(C[self.grid.idx(x)] for x in path) + 3
        if np.linalg.norm(dst - p) < 0.26 and clear(dst) <= max(worst, 4) or np.linalg.norm(dst - p) < 0.05:
            q, final = dst, True
        else:
            q, final = path[min(6, len(path) - 1)], False
            for x in path[6:]:
                if np.linalg.norm(x - p) > 0.20 or clear(x) > min(worst, 4): break
                q = x
            if np.linalg.norm(q - dst) < 0.02: q, final = dst, True
        if j["tries"] and not final: q = np.clip(q + self.rng.normal(0, 0.015, 2), [-0.58, -0.32], [0.58, 0.14])
        j.update(sub=q.copy(), final=final, t=0, ob0=pose[:, :2].copy(), last=torch.zeros(1, 3), gy=self.gyaw(i, pose[i, 2]))

    # ---- one 10 Hz step ----------------------------------------------------------------------------------
    def step(self, pose, rod):
        """pose (n,3) letters, rod (2,3) current commanded rod tips -> new rod positions (2,3)."""
        self.t += 1
        if self.slot_of is None: self.assign(pose)
        self.refresh(pose)
        new = rod.copy()
        for a in (0, 1):
            j = self.job[a]
            if j:
                i = j["i"]; d = np.linalg.norm(pose[i, :2] - j["sub"]); dy = abs(wrap(pose[i, 2] - j["gy"]))
                if (not j["hand"] and self.placed[i]) or (j["hand"] and np.linalg.norm(pose[i, :2] - j["dst"]) < 0.03):
                    self.fails[i] = 0; self.job[a] = j = None
                elif not j["final"] and d < 0.025: self.subgoal(j, pose)
                elif j["t"] > 160:
                    self.stats["timeouts"] += 1; j["tries"] += 1
                    o = [k for k in range(self.n) if k != i]; rd = rect_dist(pose[o, :2], pose[i, :2], pose[i, 2])
                    self.miss.append(dict(c=self.chars[i], final=j["final"], hand=j["hand"], d=round(1000 * d), dy=round(math.degrees(dy)), rod=round(1000 * float(np.linalg.norm(rod[a, :2] - pose[i, :2]))), z=round(1000 * rod[a, 2]),
                                          near=[round(1000 * float(x)) for x in np.sort(rect_dist(pose[i, :2][None], pose[o, :2], pose[o, 2]))[:3]], gnear=[round(1000 * float(x)) for x in np.sort(rect_dist(j["sub"][None], pose[o, :2], pose[o, 2]))[:2]], wait=j.get("wait", 0)))
                    if j["tries"] > 1: self.fails[i] += 1; self.job[a] = j = None
                    else: self.subgoal(j, pose)
            if j is None:
                if a == self.prio: self.prio = 1 - a
                self.job[a] = j = self.pick(a, pose)
                if j: self.subgoal(j, pose)
            new[a] = self.go_home(a, rod[a]) if j is None else self.push(j, pose, rod[a])
        # keep the arms apart: the one without priority lifts and backs away
        if new[1, 0] - new[0, 0] < SEP:
            if self.job[self.prio] is None: self.prio = 1 - self.prio
            y = 1 - self.prio; self.stats["yields"] += 1
            up = min(rod[y, 2] + VZ, Z_UP); du = (-1 if y == 0 else 1) * V_UP * (1 if up > 0.045 else 0)
            new[y] = [np.clip(rod[y, 0] + du, -U_LIM, U_LIM), rod[y, 1], up]
            if self.job[self.prio]: self.job[self.prio]["t"] += 1
            if self.job[y]:
                j = self.job[y]; j["last"] = torch.zeros(1, 3); j["wait"] = j.get("wait", 0) + 1
                if j["wait"] > 25: self.job[y] = None                       # give up the spot and look for other work
            if new[1, 0] - new[0, 0] < SEP - 0.04: new[self.prio] = rod[self.prio]
        else:
            for a in (0, 1):
                if self.job[a]: self.job[a]["t"] += 1
            if self.job[self.prio] is None: self.prio = 1 - self.prio
        return new

    def go_home(self, a, r):
        up = min(r[2] + VZ, Z_UP)
        d = HOME[a] - r[:2]; n = np.linalg.norm(d)
        return np.r_[r[:2] + (d * min(1, V_UP / max(n, 1e-6)) if up > 0.06 else 0), up]

    def push(self, j, pose, r):
        i, q = j["i"], j["sub"]; T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float)
        oth = np.array([k for k in range(self.n) if k != i])
        rel = pose[oth, :2]
        near = np.minimum(np.minimum(np.linalg.norm(rel - pose[i, :2], axis=1), np.linalg.norm(rel - q, axis=1)), np.linalg.norm(rel - r[:2], axis=1))
        k3 = oth[np.argsort(near)[:NOBS]]
        L, Ly, P, Pz = T(pose[i, :2] - q)[None], T(pose[i, 2])[None], T(r[:2] - q)[None], T(r[2])[None]
        gy = T(j["gy"])[None]; bx, oh = self.boxes[i:i + 1], self.onehot[i:i + 1]
        O, Oy = T(pose[k3, :2] - q)[None], T(pose[k3, 2])[None]
        present = (O.norm(dim=-1) < 0.45).float()
        obs = build_obs(L, Ly, gy, bx, oh, P, Pz, O, Oy, present, T(j["ob0"][k3] - q)[None], j["last"], T(min(j["t"] / 200, 0.7))[None])
        with torch.inference_mode():
            a = hover_jitter(self.actor({"policy": obs}).clamp(-1, 1), Pz)
        # nothing has moved for 2.5 s: lift, step aside for a moment, come at it from somewhere else
        here = np.r_[pose[i, :2], 0.03 * pose[i, 2]]
        if j.get("mark") is None or np.linalg.norm(here - j["mark"]) > 0.0015: j["mark"], j["still"] = here, 0
        j["still"] = j.get("still", 0) + 1
        if j["still"] > 25:
            j["burst"], j["still"] = 7, 0; th = self.rng.uniform(-math.pi, math.pi); j["dir"] = T([[math.cos(th), math.sin(th), 1.0]])
        if j.get("burst", 0) > 0:
            j["burst"] -= 1; a = j["dir"].clone()
        d = rod_target(a, P, Pz, L, Ly, bx, T(pose[oth, :2] - q)[None], T(pose[oth, 2])[None], lim=2.0)[0].numpy()
        if r[2] < 0.045:
            for ax in (0, 1):
                if (pose[i, ax] > FENCE[1, ax] and d[ax] > 0) or (pose[i, ax] < FENCE[0, ax] and d[ax] < 0): d[:2] = 0; d[2] = VZ
        j["last"] = a.clone()
        n = r + d
        return np.r_[np.clip(n[0], -U_LIM, U_LIM), np.clip(n[1], V_LO, V_HI), n[2]]

    @property
    def done(self):
        return bool(self.placed.all()) and not any(self.job)
